"""Scripted chat over the chat_server line protocol, no window (task chat-accept-tracker).

Renders turns with the same chat template code as the window (chat_core), optionally fills the context with the
binder first, then runs each turn: append its frame, optional `drafter` command, `gen MAX SEED 1.0 EOS`.
Writes OUT/run.json (per turn: token-id sha256, counts, timings, R-line totals, the DONE line) and
OUT/context-<turn>.u32 (the session's token ids right before each gen, for a dspark_loop run on the same ids).

Usage: proto_run.py OUT [--fill N] [--turns K] [--max N] [--seed S] [--effort 0.9] [--drafters none,dspark,...]
                        [--stats] -- ENGINE_COMMAND...
--drafters: one entry per turn (cycled); an entry `-` sends no drafter command.
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chat_core as core

PROMPTS = [
    "Explain how a bicycle derailleur shifts gears, step by step, and why chains wear out.",
    "Now write a short Python function that estimates chain wear from the measured length of 24 links, with a docstring.",
    "Summarize our conversation in three bullet points.",
    "What are two common mistakes people make when adjusting the rear derailleur limit screws?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fill", type=int, default=0)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--max", type=int, default=256)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--effort", type=float, default=0.9)
    ap.add_argument("--drafters", default="-")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--repeats", type=int, default=1, help="New chat (reset), the same fill and turns again, seed + 1000 per repeat")
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: proto_run.py OUT [options] -- ENGINE_COMMAND...")
    cut = argv.index("--")
    a = ap.parse_args(argv[:cut])
    cmd = argv[cut + 1:]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = core.Tok()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    lines_log = open(out / "protocol.log", "w")
    run = {"cmd": cmd, "args": vars(a), "turns": []}

    def send(s):
        p.stdin.write(s + "\n"); p.stdin.flush()
        lines_log.write("> " + (s if len(s) < 200 else s[:200] + f" ... ({len(s.split()) - 1} ids)") + "\n")

    def read():
        l = p.stdout.readline()
        if not l:
            raise SystemExit("engine exited")
        l = l.rstrip("\n")
        if not l.startswith("T "):
            lines_log.write("< " + l + "\n"); lines_log.flush()
        if l.startswith("INFO"):
            run.setdefault("info", []).append(l)
        return l

    def until(prefix):
        while True:
            l = read()
            if l.startswith("ERR"):
                raise SystemExit(l)
            if l.startswith(prefix):
                return l

    t0 = time.time()
    run["ready"] = until("READY")
    ctx_ids = list(tok.base)
    send("append " + " ".join(map(str, tok.base))); until("OK append")
    send("base"); until("OK base")
    for rep in range(a.repeats):
        if rep:
            send("reset"); until("OK reset")
            ctx_ids = list(tok.base)
        first = True
        pre = list(tok.effort_block(a.effort))
        if a.fill:
            body = core.binder_body()
            aff_a, aff_z = core.affixes(tok, True)
            need = a.fill - len(ctx_ids) - len(pre) - len(aff_a) - len(aff_z)
            intro, ids, _ = core.prepare_fill(tok, body, 0, need, True)
            head = pre + aff_a + intro + ids + aff_z
            tf = time.time()
            for i in range(0, len(head), 2048):
                send("append " + " ".join(map(str, head[i:i + 2048]))); until("OK append")
            run["fill"] = {"tokens": len(head), "s": round(time.time() - tf, 2)}
            ctx_ids += head
            pre, first = [], False
        drafters = a.drafters.split(",")
        close = []
        for k in range(a.turns):
            text = PROMPTS[k % len(PROMPTS)]
            frame = close + pre + (tok.first_frame(text) if first else tok.next_frame(text))
            pre, first = [], False
            for i in range(0, len(frame), 2048):
                send("append " + " ".join(map(str, frame[i:i + 2048]))); until("OK append")
            ctx_ids += frame
            (out / f"context-{rep}-{k}.u32" if a.repeats > 1 else out / f"context-{k}.u32").write_bytes(b"".join(int(x).to_bytes(4, "little") for x in ctx_ids))
            d = drafters[k % len(drafters)]
            if d != "-":
                send(f"drafter {d}"); until("OK drafter")
            send(f"gen {a.max} {a.seed + 1000 * rep + k} 1.0 {tok.EOS}")
            toks, rounds = [], []
            while True:
                l = read()
                if l.startswith("T "):
                    toks.append(int(l.split()[1]))
                elif l.startswith("R "):
                    rounds.append({kv.split("=")[0]: kv.split("=")[1] for kv in l.split()[1:]})
                elif l.startswith("DONE"):
                    done = l; break
                elif l.startswith("ERR"):
                    raise SystemExit(l)
            f = {kv.split("=")[0]: kv.split("=")[1] for kv in done.split()[1:]}
            n, rest = int(f["n"]), float(f["rest_ms"])
            spec = [r for r in rounds if r["kind"] == "0"]
            turn = {"repeat": rep, "turn": k, "seed": a.seed + 1000 * rep + k, "drafter": d, "context_at_gen": len(ctx_ids), "n": n, "reason": f["reason"],
                    "sha256": hashlib.sha256(" ".join(map(str, toks)).encode()).hexdigest(),
                    "ttft_ms": float(f["ttft_ms"]), "rest_ms": rest, "tok_s_after_first": (n - 1) * 1000 / rest if rest > 0 else None,
                    "rounds": len(rounds), "spec_rounds": len(spec),
                    "tokens_per_round": (n - 1) / len(rounds) if rounds else None,
                    "accepted": sum(int(r["a"]) for r in rounds), "submitted": sum(int(r["k"]) for r in rounds),
                    "draft_ms": sum(float(r["dms"]) for r in rounds), "verify_ms": sum(float(r["vms"]) for r in rounds),
                    "done": done}
            run["turns"].append(turn)
            print(json.dumps({x: turn[x] for x in ("repeat", "turn", "drafter", "context_at_gen", "n", "reason", "sha256", "tok_s_after_first", "tokens_per_round")}), flush=True)
            ctx_ids += toks
            close = [] if f["reason"] == "eos" else ([] if toks and toks[-1] == tok.END else [tok.END]) + [tok.EOS]
            if a.stats:
                send("stats"); run["turns"][-1]["stats"] = until("STATS")
    run["wall_s"] = round(time.time() - t0, 1)
    (out / "run.json").write_text(json.dumps(run, indent=1))
    p.stdin.close(); p.wait(timeout=60)


if __name__ == "__main__":
    main()
