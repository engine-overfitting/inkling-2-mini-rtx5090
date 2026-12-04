"""Fake chat_server for GUI tests: same line protocol, canned reply.
STUB_DRAFTERS=dspark,dflash2 (default) | none: the drafters it claims to have loaded. With a drafter active, the reply
is cut into speculative rounds (R lines before their T lines) with a deterministic accepted count, and DONE carries the
engine counters, so a test can check that the window's tracker shows the engine's own numbers."""
import os, random, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import chat_core as g
t = g.Tok()
reply = ("Here is a small example:\n\n```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\n\n"
         "Use `fib(10)` to get **55**. The attached file was read, and the loop runs in O(n) time; it works for any non-negative n.")
ids = ([t.MODEL, t.THINK] + t.encode_text("The user wants a Fibonacci helper. Iterative is simplest; mention complexity." + " Let me think more." * int(os.environ.get("STUB_THINK_N", "0"))) + [t.END, t.MODEL, t.TEXT]
       + t.encode_text(reply) + [t.END, t.EOS])
loaded = [d for d in os.environ.get("STUB_DRAFTERS", "dspark,dflash2").split(",") if d and d != "none"]
active = loaded[0] if loaded else "none"
width = int(os.environ.get("STUB_WIDTH", {"dspark": 3, "dflash2": 5}.get(active, 0))) if active != "none" else 0
n = 0
cursor = 0  # position in the canned reply: a gen continues where the last one stopped (MAX / STOP ids honoured)
print("READY ms=1", flush=True)
print(f"INFO arena_mib=29000 reserve_mib={700 * len(loaded)} drafters={','.join(loaded) or 'none'} active={active} width={width}", flush=True)
for l in sys.stdin:
    c = l.split()[0]
    if c == "append":
        cursor = 0  # a new turn starts a fresh canned reply
        n += len(l.split()) - 1; time.sleep(0.15); print(f"OK append len={n} ms=100 computed={len(l.split())-1}", flush=True)
    elif c == "base": print(f"OK base len={n} ms=1", flush=True)
    elif c == "drafter":
        active = l.split()[1]
        width = int(os.environ.get("STUB_WIDTH", {"dspark": 3, "dflash2": 5}.get(active, 0))) if active != "none" else 0
        print(f"OK drafter name={active} width={width} len={n}", flush=True)
    elif c == "gen":
        parts = l.split()
        mx, seed, stops = int(parts[1]), int(parts[2]), {int(x) for x in parts[4:]}
        rng = random.Random(seed)
        full = ids[cursor:]
        use, stopped = [], False
        for i in full[:mx]:
            use.append(i)
            if i in stops:
                stopped = True
                break
        reason = "eos" if stopped else "max"
        k = 0
        if active == "none":
            for i in use:
                k += 1; print("T", i, int(time.time()*1e6), n + k, flush=True); time.sleep(0.002)
            n += len(use)
            print(f"DONE reason={reason} n={len(use)} ttft_ms=5 rest_ms=1000 len={n}", flush=True)
        else:
            print("T", use[0], int(time.time()*1e6), n + 1, flush=True); k = 1
            rounds = spec = sub = acc = crounds = csub = cacc = 0; dms = vms = 0.0
            while k < len(use):
                left = len(use) - k
                w = min(width, left - 1)
                a = min(rng.randint(0, w), w) if w > 0 else 0
                emit = use[k:k + a + 1]
                ph = 1 if t.THINK in ids[:cursor + k] and t.TEXT not in ids[:cursor + k] else (2 if t.TEXT in ids[:cursor + k] else 0)
                d_ms, v_ms = 0.9, 7.5 + 0.3 * w
                cp = w > 0 and rounds % 5 == 4  # every 5th round a copy round (kind 3)
                print(f"R d={active} w={width} k={w} v={w} a={a} n={len(emit)} ctx={n + k} ph={ph} dms={d_ms:.3f} vms={v_ms:.3f} kind={3 if cp else (0 if w else 2)}"
                      + (" c=9" if cp else ""), flush=True)
                rounds += 1; dms += d_ms; vms += v_ms
                if cp: csub += w; cacc += a; crounds += 1
                else: spec += 1 if w else 0; sub += w; acc += a
                us = int(time.time()*1e6)
                for i in emit:
                    k += 1; print("T", i, us, n + k, flush=True)
                time.sleep(0.005)
            n += len(use)
            print(f"DONE reason={reason} n={len(use)} ttft_ms=5 rest_ms=1000 len={n} rounds={rounds} spec_rounds={spec} sub={sub} acc={acc} "
                  f"draft_ms={dms:.2f} verify_ms={vms:.2f} drafter={active} width={width} copy_l=7 copy_rounds={crounds} copy_sub={csub} copy_acc={cacc}", flush=True)
        cursor = 0 if use[-1] == t.EOS else cursor + len(use)
    elif c == "stats": print(f"STATS len={n} kv_n={n} arena_free_mib=1000 device_free_mib=300", flush=True)
    elif c == "reset": n = 22; cursor = 0; print("OK reset len=22 ms=1", flush=True)
    elif c == "quit": break
