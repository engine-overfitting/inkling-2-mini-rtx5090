"""Command-line chat for the Inkling engine (task chat-cli). No Qt. Same engine process, line protocol, chat template
and sampling as the window (chat_gui.py); the shared logic lives in chat_core.py.

  chat_cli.py [repl] [--drafter D] [--copy L] [--no-thinking]   interactive chat in this terminal
  chat_cli.py serve [--drafter D] [--copy L] [--sock PATH]       one engine held for agents, on a unix socket
  chat_cli.py ask [--new] [--effort X] [--max N] [--json] [--log FILE] MESSAGE|-
  chat_cli.py status [--wait SECS]     chat_cli.py stop

Normally started through cli.sh (environment set-up like run.sh). It never writes the user's acceptance log
(.cache/chat/accept-log.jsonl); `ask --log FILE` writes the file you name, nothing else is recorded."""
import argparse, fcntl, json, os, queue, random, shlex, signal, socket, socketserver, subprocess, sys, threading, time
from pathlib import Path

import accept_stats as acc  # only acc.kv, the line parser; the CLI never calls acc.append_log
import chat_core as core

WS = Path(os.environ.get("WS", Path(__file__).resolve().parents[1]))
STATE_DIR = Path(os.environ.get("CHAT_CLI_DIR") or WS / ".cache/chat")
DRAFTERS = ("none", "dspark", "dflash2", "alternate", "both")
EFFORT_DEFAULT = 0.9  # High, the chat template's default (the window's default too)


class EngineError(RuntimeError):
    pass


def parse_effort(s):
    """Name from chat_core.EFFORT (case-insensitive) or a number in 0..1."""
    for n, v in core.EFFORT:
        if s.strip().lower() == n.lower():
            return v
    try:
        v = float(s)
    except ValueError:
        raise ValueError(f"effort must be one of {', '.join(n for n, _ in core.EFFORT)} or a number 0..1")
    if not 0.0 <= v <= 1.0:
        raise ValueError("effort number must be in 0..1")
    return v


def engine_command(drafter, copy, fast_kv=False, target_head=None, width=None, dflash2=None):
    """gpu-run + chat_server, the way run.sh starts it (declares 30 GiB; the window and the CLI exclude each other)."""
    helper = Path(__file__).resolve().with_name("engine-bin.sh")
    try:
        binp = subprocess.check_output(["bash", str(helper)], text=True).strip()
    except subprocess.CalledProcessError as exc:
        raise EngineError(f"unable to prepare chat engine (exit {exc.returncode})") from exc
    cmd = ["gpu-run", "--who", "cli-chat", "--why", "command-line chat (user request)", "--mem", "30", "--wait", "600",
           "--", binp]
    if drafter is not None:
        cmd += ["--drafter", "both" if drafter == "alternate" else drafter]
    if dflash2 is not None:
        cmd += ["--dflash2", dflash2]
    if width is not None:
        cmd += ["--width", str(width)]
    if fast_kv:
        cmd.append("--fast-kv")
    if target_head is not None:
        cmd += ["--target-head", target_head]
    if copy is not None:
        cmd += ["--copy", str(copy)]
    return cmd


class Chat:
    """One engine process and one chat on it. Not thread-safe: callers serialize turn() / new_chat()."""

    def __init__(self, argv, drafter, log_path=None):
        self.tok = core.Tok()
        self.want = "alternate" if drafter == "both" else drafter
        self.q = queue.Queue()
        self.log = open(log_path, "ab") if log_path else None
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log or None,
                                     text=True, bufsize=1)
        threading.Thread(target=self._reader, daemon=True).start()
        self.loaded, self.eng_drafter, self.eng_width = [], "none", 0
        self.first, self.sent_effort, self.close_ids = True, None, []
        self.ctx = 0
        self.effort = EFFORT_DEFAULT
        self.max_answer, self.max_think = core.REPLY_MAX, core.THINK_MAX  # defaults of turn(); --max / --max-thinking
        self.last = None  # result of the latest reply
        self.rng = random.Random()
        self.notice = None
        self.append_turn = False
        self.ready = False

    # ---- plumbing
    def _reader(self):
        for line in self.proc.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put("EXIT")

    def send(self, s):
        try:
            self.proc.stdin.write(s + "\n")
            self.proc.stdin.flush()
        except Exception:
            raise EngineError("engine process is gone")

    def next(self, timeout=None):
        try:
            l = self.q.get(timeout=timeout)
        except queue.Empty:
            return None
        if l == "EXIT":
            self.q.put("EXIT")
            raise EngineError("engine process exited (see the engine log)")
        return l

    def _until(self, prefix, abort=None, on_line=None):
        """Read lines until one starts with `prefix`; INFO lines are digested on the way. ERR raises."""
        while True:
            l = self.next(0.1)
            if l is None:
                if abort and abort():
                    return None
                continue
            if l.startswith("INFO"):
                self._info(l)
            elif l.startswith("ERR"):
                raise EngineError(l[4:])
            elif on_line:
                on_line(l)
            if l.startswith(prefix):
                if l.startswith(("OK append ", "OK reset ")):
                    self.eng_width = int(acc.kv(l).get("width", self.eng_width))
                return l

    def _info(self, l):
        f = acc.kv(l)
        if "append_turn" in f:
            self.append_turn = f["append_turn"] == "1"
        if "drafters" in f:
            self.loaded = [] if f["drafters"] == "none" else f["drafters"].split(",")
            self.eng_drafter = f.get("active", "none")
            self.eng_width = int(f.get("width", 0))
        if "notice" in f:
            self.notice = f["notice"].replace("_", " ")

    # ---- life cycle
    def start(self):
        """Wait for the engine, load the system prompt, remember it as the new-chat state."""
        self._until("READY", abort=lambda: False)
        self.send("append " + " ".join(map(str, self.tok.base)))
        self._until("OK append")
        self.send("base")
        l = self._until("OK base")
        self.ctx = int(acc.kv(l)["len"])
        if self.want is None or self.want == "alternate" and len(self.loaded) < 2:
            self.want = self.eng_drafter
        elif self.want != "alternate" and self.want != self.eng_drafter:
            self.set_drafter(self.want)
        self.ready = True

    def set_drafter(self, name):
        if name not in DRAFTERS:
            raise ValueError(f"drafter must be one of {', '.join(DRAFTERS)}")
        if name == "both":
            name = "alternate"
        if name == "alternate":
            if len([d for d in ("dspark", "dflash2") if d in self.loaded]) < 2:
                raise ValueError("alternate needs both drafters loaded (start with --drafter alternate)")
        elif name != "none" and name not in self.loaded:
            raise ValueError(f"{name} is not loaded; restart with --drafter {name} or --drafter alternate")
        self.want = name

    def drafter_for_reply(self):
        if self.want == "alternate":
            return self.rng.choice([d for d in ("dspark", "dflash2") if d in self.loaded])
        return self.want

    def new_chat(self):
        self.send("reset")
        l = self._until("OK reset")
        self.ctx = int(acc.kv(l)["len"])
        self.first, self.sent_effort, self.close_ids = True, None, []

    def close(self):
        try:
            self.send("quit")
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        if self.log:
            self.log.close()

    # ---- one user turn
    def turn(self, message, effort=None, max_tokens=None, emit=None, interrupted=None, max_think=None):
        """Send `message`, stream the reply. emit(kind, text) gets 'thinking' / 'answer' pieces as they decode; an exception
        from emit (a client that went away) or interrupted() -> True stops the reply (the engine ends it after the next
        round and the chat stays consistent). max_tokens caps ANSWER tokens only; max_think bounds the thinking
        (chat_core.next_gen). Returns the result dict."""
        T = self.tok
        eff = self.effort if effort is None else effort
        delta = core.build_delta(T, self.first, self.sent_effort, eff, self.close_ids, message)
        room = core.CAPACITY - self.ctx - core.RESERVE
        if len(delta) > room:
            raise EngineError(f"message is {len(delta):,} tokens but only {max(room, 0):,} fit in the remaining context")
        self.first, self.sent_effort, self.close_ids = False, eff, []
        t0 = time.time()
        stop = [False]
        dead = [False]

        def want_stop():
            if interrupted and interrupted():
                stop[0] = True
            return stop[0]

        try:
            for i in range(0, len(delta), core.SLICE):
                command = "append_turn " if i == 0 and self.append_turn else "append "
                self.send(command + " ".join(map(str, delta[i:i + core.SLICE])))
                try:
                    l = self._until("OK append")
                except KeyboardInterrupt:  # finish reading the message so the chat stays well formed
                    stop[0] = True
                    l = self._until("OK append")
                self.ctx = int(acc.kv(l)["len"])
            d = self.drafter_for_reply()
            if self.loaded and d != self.eng_drafter:
                self.send(f"drafter {d}")
                acknowledged = acc.kv(self._until("OK drafter"))
                self.eng_drafter, self.eng_width = acknowledged["name"], int(acknowledged["width"])
        except EngineError:
            raise
        max_ans = self.max_answer if max_tokens is None else max_tokens
        max_th = self.max_think if max_think is None else max_think
        segs, ids_seen, kind = [], [], None
        sent_stop = [False]
        tot = {"n": 0, "ms": 0.0, "rounds": 0, "drafter": "none", "slices": 0}

        def out(k, text):
            if not text or dead[0] or not emit:
                return
            try:
                emit(k, text)
            except Exception:
                dead[0] = True
                stop[0] = True

        class Seg:
            def __init__(s, k):
                s.kind, s.ids, s.text = k, [], ""

            def flush(s, final=False):
                txt = T.decode(s.ids)
                if not final and txt.endswith("�"):
                    return
                if txt.startswith(s.text):
                    out(s.kind, txt[len(s.text):])
                    s.text = txt

        cur = None
        ttft = None
        reason = None
        while reason is None:
            n_think = sum(len(x.ids) for x in segs if x.kind == "thinking")
            n_ans = sum(len(x.ids) for x in segs if x.kind == "answer")
            if want_stop():
                reason = "stopped"
                break
            ng, stops, why = core.next_gen(T, self.ctx, n_think, n_ans, any(x.kind == "answer" for x in segs), max_ans, max_th)
            if why:
                reason = why
                break
            self.send(f"gen {ng} {random.randrange(1 << 31)} {core.TEMP} {' '.join(map(str, stops))}")
            sent_stop[0] = False
            done = None
            while done is None:
                try:
                    l = self.next(0.05)
                    if want_stop() and not sent_stop[0]:
                        self.send("stop")
                        sent_stop[0] = True
                except KeyboardInterrupt:
                    stop[0] = True
                    continue
                if l is None:
                    continue
                if l.startswith("T "):
                    if ttft is None:
                        ttft = time.time() - t0
                    i = int(l.split()[1])
                    ids_seen.append(i)
                    self.ctx = int(l.split()[3])
                    if i == T.EOS or i == T.MODEL:
                        kind = None
                        continue
                    if i == T.END:
                        if cur:
                            cur.flush(True)
                        kind, cur = None, None
                        continue
                    if kind is None and i in (T.TEXT, T.THINK):
                        kind = i
                        cur = Seg("thinking" if i == T.THINK else "answer")
                        segs.append(cur)
                        continue
                    if kind is None:  # visible text without a block header
                        kind = T.TEXT
                        cur = Seg("answer")
                        segs.append(cur)
                    cur.ids.append(i)
                    cur.flush()
                elif l.startswith("DONE"):
                    done = l
                elif l.startswith("INFO"):
                    self._info(l)
                elif l.startswith("ERR"):
                    raise EngineError(l[4:])
            f = acc.kv(done)
            self.eng_width = int(f.get("width", self.eng_width))
            tot["n"] += int(f.get("n", 0))
            tot["ms"] += float(f.get("rest_ms", 0)) + (float(f.get("ttft_ms", 0)) if tot["slices"] else 0.0)
            tot["rounds"] += int(f.get("rounds", 0))
            tot["slices"] += 1
            if "drafter" in f:
                tot["drafter"] = f["drafter"]
            self.ctx = int(f["len"])
            reason = core.after_gen(T, f.get("reason", "?"), ids_seen[-1] if ids_seen else None)
        for s in segs:
            s.flush(True)
        self.close_ids = core.close_ids_after(T, reason, ids_seen)
        n, rest, rounds = tot["n"], tot["ms"], tot["rounds"]
        res = {
            "thinking": "".join(s.text for s in segs if s.kind == "thinking").strip(),
            "answer": "".join(s.text for s in segs if s.kind == "answer").strip(),
            "n_thinking_tokens": sum(len(s.ids) for s in segs if s.kind == "thinking"),
            "n_answer_tokens": sum(len(s.ids) for s in segs if s.kind == "answer"),
            "tok_s": round((n - 1) * 1000 / rest, 2) if rest > 0 else None,
            "context_tokens": self.ctx,
            "drafter": tot["drafter"],
            "stop_reason": reason,
            "tokens_per_round": round(n / rounds, 2) if rounds else None,
            "ttft_s": round(ttft, 2) if ttft is not None else None,
            "n_tokens": n,
        }
        self.last = res
        return res


# ------------------------------------------------------------------ REPL
def make_chat(a):
    argv = shlex.split(a.engine_cmd) if a.engine_cmd else engine_command(a.drafter, a.copy, a.fast_kv, a.target_head, a.width, a.dflash2)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    chat = Chat(argv, a.drafter, STATE_DIR / "cli-engine.log")
    if getattr(a, "max", None):
        chat.max_answer = a.max
    if getattr(a, "max_thinking", None):
        chat.max_think = a.max_thinking
    return chat


def repl(a):
    tty = sys.stdout.isatty()
    dim = (lambda s: f"\033[2m{s}\033[0m") if tty else (lambda s: s)
    try:
        import readline  # noqa: F401  line editing for input()
    except ImportError:
        pass
    print(f"starting the engine (drafter {a.drafter or 'engine default'}); log: {STATE_DIR / 'cli-engine.log'}", flush=True)
    chat = make_chat(a)
    try:
        chat.start()
    except (EngineError, KeyboardInterrupt) as e:
        print(f"engine did not start: {e}", file=sys.stderr)
        chat.close()
        return 1
    if chat.notice:
        print(f"engine: {chat.notice}")
    print(f"ready: drafter {chat.want}, context {chat.ctx:,}, thinking effort {chat.effort:g}. "
          "/new /drafter /effort /stats /quit; Ctrl-C stops a reply.", flush=True)
    try:
        while True:
            try:
                line = input("you> " if tty else "")
            except EOFError:
                break
            except KeyboardInterrupt:
                print()
                continue
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                cmd, _, arg = line[1:].partition(" ")
                arg = arg.strip()
                try:
                    if cmd in ("quit", "exit", "q"):
                        break
                    elif cmd == "new":
                        chat.new_chat()
                        print(dim(f"new chat, context {chat.ctx:,}"))
                    elif cmd == "drafter":
                        if arg:
                            chat.set_drafter(arg.lower())
                        print(f"drafter {chat.want} (loaded: {', '.join(chat.loaded) or 'none'})")
                    elif cmd == "effort":
                        if arg:
                            chat.effort = parse_effort(arg)
                        print(f"thinking effort {chat.effort:g}")
                    elif cmd == "stats":
                        r = chat.last
                        print(f"context {chat.ctx:,} / {core.CAPACITY:,}; drafter {chat.want}; effort {chat.effort:g}")
                        if r:
                            print(f"last reply: {r['n_tokens']} tokens ({r['n_thinking_tokens']} thinking), "
                                  f"{r['tok_s']} tok/s, {r['tokens_per_round']} tokens/round, first token {r['ttft_s']} s, "
                                  f"drafter {r['drafter']}, [{r['stop_reason']}]")
                    elif cmd == "help":
                        print("/new  /drafter none|dspark|dflash2|alternate  /effort NAME|0..1  /stats  /quit")
                    else:
                        print(f"unknown command /{cmd} (try /help)")
                except ValueError as e:
                    print(e)
                except EngineError as e:
                    print(f"engine error: {e}", file=sys.stderr)
                    break
                continue
            state = {"kind": None}

            def emit(kind, text):
                if kind == "thinking" and a.no_thinking:
                    return
                if state["kind"] != kind:
                    if state["kind"] is not None:
                        print("\n" if tty else "\n</thinking>\n" if state["kind"] == "thinking" else "\n")
                    if not tty and kind == "thinking":
                        print("<thinking>")
                    state["kind"] = kind
                print(dim(text) if kind == "thinking" and tty else text, end="", flush=True)

            try:
                r = chat.turn(line, emit=emit)
            except EngineError as e:
                print(f"\nengine error: {e}", file=sys.stderr)
                break
            if not tty and state["kind"] == "thinking":
                print("\n</thinking>", end="")
            print()
            print(dim(f"[{r['n_tokens']} tokens, {r['tok_s']} tok/s, {r['drafter']}, context {r['context_tokens']:,}"
                      f"{'' if r['stop_reason'] == 'eos' else ', ' + r['stop_reason']}]"), flush=True)
    finally:
        chat.close()
    return 0


# ------------------------------------------------------------------ serve / ask / status / stop
def paths(a):
    sock = Path(a.sock) if getattr(a, "sock", None) else STATE_DIR / "cli.sock"
    return sock, Path(str(sock) + ".lock")


def lock_held(lockp):
    """True when a live `serve` holds the lock file."""
    try:
        fd = os.open(lockp, os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def serve(a):
    sockp, lockp = paths(a)
    sockp.parent.mkdir(parents=True, exist_ok=True)
    lockf = open(lockp, "a+")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lockf.seek(0)
        print(f"a server is already running (lock {lockp}, {lockf.read().strip() or 'pid unknown'}); use `status` / `stop`",
              file=sys.stderr)
        return 3
    lockf.truncate(0)
    lockf.write(f"pid {os.getpid()}\n")
    lockf.flush()
    if sockp.exists():
        sockp.unlink()  # stale socket of a dead server (we hold the lock)
    print(f"starting the engine (drafter {a.drafter or 'engine default'}); log: {STATE_DIR / 'cli-engine.log'}", flush=True)
    chat = make_chat(a)
    turn_lock = threading.Lock()
    stopping = threading.Event()
    srv_box = []
    try:
        chat.start()
    except (EngineError, KeyboardInterrupt) as e:
        print(f"engine did not start: {e}", file=sys.stderr)
        chat.close()
        return 1

    def status_obj():
        return {"ok": True, "ready": True, "pid": os.getpid(), "context_tokens": chat.ctx, "capacity": core.CAPACITY,
                "drafter": chat.want, "loaded": chat.loaded, "active_drafter": chat.eng_drafter, "width": chat.eng_width,
                "effort": chat.effort, "busy": turn_lock.locked(),
                "last_tok_s": chat.last["tok_s"] if chat.last else None}

    class H(socketserver.StreamRequestHandler):
        def reply(self, obj):
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()

        def handle(self):
            try:
                req = json.loads(self.rfile.readline())
            except Exception:
                return self.reply({"ok": False, "error": "bad request"})
            op = req.get("op")
            try:
                if op == "status":
                    return self.reply(status_obj())
                if op == "stop":
                    self.reply({"ok": True})
                    threading.Thread(target=request_shutdown, daemon=True).start()
                    return
                if op == "ask":
                    return self.ask(req)
                self.reply({"ok": False, "error": f"unknown op {op}"})
            except (BrokenPipeError, ConnectionError):
                pass

        def ask(self, req):
            gone = threading.Event()

            def emit(kind, text):
                try:
                    self.reply({"event": "delta", "kind": kind, "text": text})
                except OSError:
                    gone.set()
                    raise

            with turn_lock:  # one turn at a time; a second client waits here
                if stopping.is_set():
                    return self.reply({"ok": False, "error": "server is stopping"})
                try:
                    if req.get("new"):
                        chat.new_chat()
                    eff = parse_effort(str(req["effort"])) if req.get("effort") is not None else None
                    if eff is not None:
                        chat.effort = eff
                    mx = req.get("max")
                    mt = req.get("max_thinking")
                    r = chat.turn(req["message"], max_tokens=int(mx) if mx else None, max_think=int(mt) if mt else None,
                                  emit=emit if req.get("stream") else None,
                                  interrupted=lambda: stopping.is_set() or gone.is_set())
                except (EngineError, ValueError, KeyError) as e:
                    return self.reply({"ok": False, "error": str(e)})
            r["ok"] = True
            try:
                self.reply(r)
            except OSError:
                pass

    class Srv(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    def request_shutdown():
        stopping.set()
        srv_box[0].shutdown()

    srv = Srv(str(sockp), H)
    srv_box.append(srv)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=request_shutdown, daemon=True).start())
    print(f"READY: chat server on {sockp} (drafter {chat.want}, context {chat.ctx:,}); "
          f"ask with `cli.sh ask MESSAGE`, stop with `cli.sh stop`", flush=True)
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        stopping.set()
    finally:
        stopping.set()
        srv.server_close()
        with turn_lock:  # a running reply was told to stop; wait for it before the engine is closed
            chat.close()
        try:
            sockp.unlink()
        except OSError:
            pass
        lockf.close()
        try:
            lockp.unlink()
        except OSError:
            pass
    print("server stopped; engine closed, GPU released", flush=True)
    return 0


def rpc(sockp, req, on_event=None, timeout=None):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    s.connect(str(sockp))
    s.sendall((json.dumps(req) + "\n").encode())
    f = s.makefile("rb")
    try:
        for line in f:
            o = json.loads(line)
            if o.get("event") == "delta":
                if on_event:
                    on_event(o)
                continue
            return o
    finally:
        s.close()
    return {"ok": False, "error": "server closed the connection"}


def not_running(a, lockp):
    return "server is starting (engine loading); retry or use `status --wait`" if lock_held(lockp) else \
        "no server running; start one with `cli.sh serve` (in the background)"


def wait_ready(a, secs):
    sockp, lockp = paths(a)
    end = time.time() + secs
    while True:
        try:
            return rpc(sockp, {"op": "status"}, timeout=10)
        except OSError:
            if time.time() >= end:
                return None
            time.sleep(0.5)


def cmd_status(a):
    sockp, lockp = paths(a)
    o = wait_ready(a, a.wait) if a.wait else None
    if o is None:
        try:
            o = rpc(sockp, {"op": "status"}, timeout=10)
        except OSError:
            print(json.dumps({"running": lock_held(lockp), "ready": False}) if a.json else not_running(a, lockp))
            return 1
    if a.json:
        print(json.dumps(o))
    else:
        print(f"server running (pid {o['pid']}): drafter {o['drafter']}, context {o['context_tokens']:,} / {o['capacity']:,}, "
              f"effort {o['effort']:g}{', busy' if o['busy'] else ''}")
    return 0


def cmd_ask(a):
    sockp, lockp = paths(a)
    msg = sys.stdin.read() if a.message == "-" else a.message
    msg = msg.strip("\n")
    if not msg.strip():
        print("empty message", file=sys.stderr)
        return 2
    if a.wait and wait_ready(a, a.wait) is None:
        print(not_running(a, lockp), file=sys.stderr)
        return 1
    req = {"op": "ask", "message": msg, "new": a.new, "effort": a.effort, "max": a.max, "max_thinking": a.max_thinking, "stream": a.thinking}
    if a.effort is not None:
        try:
            parse_effort(a.effort)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
    dim = (lambda s: f"\033[2m{s}\033[0m") if sys.stderr.isatty() else (lambda s: s)
    try:
        o = rpc(sockp, req, on_event=(lambda e: print(dim(e["text"]), end="", file=sys.stderr, flush=True)
                                      if e["kind"] == "thinking" else None) if a.thinking else None)
    except OSError:
        print(not_running(a, lockp), file=sys.stderr)
        return 1
    if not o.get("ok"):
        print(f"error: {o.get('error')}", file=sys.stderr)
        return 1
    o.pop("ok")
    res = {k: o[k] for k in ("thinking", "answer", "n_thinking_tokens", "n_answer_tokens", "tok_s", "context_tokens",
                             "drafter", "stop_reason")}
    if a.log:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "new": a.new, "effort": a.effort, "message": msg, **res,
               "tokens_per_round": o.get("tokens_per_round"), "ttft_s": o.get("ttft_s")}
        with open(a.log, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if a.thinking:
        print(file=sys.stderr)
    if a.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(res["answer"])
        if res["stop_reason"] != "eos":
            print(f"[reply ended: {res['stop_reason']}]", file=sys.stderr)
    return 0


def cmd_stop(a):
    sockp, lockp = paths(a)
    try:
        rpc(sockp, {"op": "stop"}, timeout=10)
    except OSError:
        if lock_held(lockp):
            print("server is still loading; send SIGTERM to the pid in " + str(lockp), file=sys.stderr)
            return 1
        print("no server running")
        return 0
    end = time.time() + a.wait
    while time.time() < end and (sockp.exists() or lock_held(lockp)):
        time.sleep(0.2)
    if lock_held(lockp):
        print("server did not exit in time", file=sys.stderr)
        return 1
    print("server stopped; GPU released")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="chat_cli.py", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd")

    def eng(sp):
        sp.add_argument("--drafter", choices=DRAFTERS, default=None,
                        help="choose a speculative drafter (default: engine preset; alternate and both load both drafters)")
        sp.add_argument("--dflash2", metavar="PATH", help="optional DFlash 2 weights location")
        sp.add_argument("--width", type=int, choices=range(1, 8), help="draft width (default: engine preset)")
        sp.add_argument("--target-head", choices=("bf16", "fp8"), help="target output-layer precision (default fp8; bf16 uses original weights)")
        sp.add_argument("--fast-kv", action="store_true", help="use NVFP4 far V under pressure")
        sp.add_argument("--copy", type=int, default=None, metavar="L", help="copy-proposal chain length 0..7 (default: the engine's)")
        sp.add_argument("--max", type=int, default=None, help=f"default cap on ANSWER tokens, thinking not counted (default {core.REPLY_MAX})")
        sp.add_argument("--max-thinking", type=int, default=None, metavar="M", help=f"default safety bound on thinking tokens (default {core.THINK_MAX})")
        sp.add_argument("--engine-cmd", default=None, help=argparse.SUPPRESS)  # tests: replaces gpu-run + chat_server

    r = sub.add_parser("repl", help="interactive chat (default)")
    eng(r)
    r.add_argument("--no-thinking", action="store_true", help="do not print the thinking")
    s = sub.add_parser("serve", help="hold one engine and listen on a unix socket")
    eng(s)
    s.add_argument("--sock", default=None, help=f"socket path (default {STATE_DIR / 'cli.sock'})")
    k = sub.add_parser("ask", help="send one user turn to the running server, print the answer")
    k.add_argument("message", help="the message, or - to read it from stdin")
    k.add_argument("--new", action="store_true", help="start a new chat first")
    k.add_argument("--effort", default=None, help="thinking effort: Off Minimal Low Medium High Max or 0..1 (sticks for later asks)")
    k.add_argument("--max", type=int, default=None, help=f"cap on ANSWER tokens, thinking not counted (default {core.REPLY_MAX})")
    k.add_argument("--max-thinking", type=int, default=None, metavar="M",
                   help=f"safety bound on thinking tokens (default {core.THINK_MAX}); stop_reason max_thinking when hit")
    k.add_argument("--json", action="store_true", help="print one JSON object instead of the answer text")
    k.add_argument("--log", default=None, metavar="FILE", help="append the turn to FILE as one JSON line")
    k.add_argument("--thinking", action="store_true", help="stream the thinking to stderr while it is generated")
    k.add_argument("--wait", type=float, default=0, metavar="SECS", help="wait up to SECS for a starting server")
    k.add_argument("--sock", default=None)
    t = sub.add_parser("status", help="is a server running")
    t.add_argument("--wait", type=float, default=0, metavar="SECS", help="wait up to SECS for the server to be ready")
    t.add_argument("--json", action="store_true")
    t.add_argument("--sock", default=None)
    o = sub.add_parser("stop", help="shut the server down (engine closed, GPU released)")
    o.add_argument("--wait", type=float, default=60, metavar="SECS")
    o.add_argument("--sock", default=None)
    if len(sys.argv if argv is None else argv) < 2 or (argv or sys.argv[1:])[0].startswith("-"):
        argv = ["repl"] + list(sys.argv[1:] if argv is None else argv)
    a = p.parse_args(argv)
    try:
        return {"repl": repl, "serve": serve, "ask": cmd_ask, "status": cmd_status, "stop": cmd_stop}[a.cmd](a)
    except EngineError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
