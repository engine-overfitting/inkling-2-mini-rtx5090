"""Print the acceptance tracker's tables from the persistent log (task chat-accept-tracker).

Usage: python accept_report.py [LOG (default .cache/chat/accept-log.jsonl)] [--since YYYY-MM-DD] [--alternate-only]

Per drafter x context bucket (<= 8k, 8k-64k, 64k-270k, > 270k) x phase (thinking / answer / other): replies, rounds,
tokens per round (pooled, and mean +- sd across replies), tok/s after the first token, acceptance by draft depth.
Then DFlash 2 against DSpark per bucket: difference of the per-reply mean tokens per round with its standard error
(sd / sqrt(n) of each side, combined), the same spread a seed sweep would show, so a difference can be read against
noise. --alternate-only keeps the replies whose drafter was drawn at random (Alternate mode): only those compare the
two drafters on the same mix of conversations."""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accept_stats as acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default=str(acc.log_path()))
    ap.add_argument("--since", default="")
    ap.add_argument("--alternate-only", action="store_true")
    a = ap.parse_args()
    recs = [r for r in acc.read_log(a.log) if r.get("ts", "") >= a.since]
    if a.alternate_only:
        recs = [r for r in recs if r.get("assign") == "alternate"]
    if not recs:
        print(f"no replies in {a.log}")
        return
    print(f"{len(recs)} replies, {recs[0]['ts']} .. {recs[-1]['ts']}  ({a.log})")
    print(acc.text_table(recs))
    g = acc.groups(recs)
    lines = []
    for b in [b for b, _ in acc.BUCKETS] + ["all"]:
        c = acc.compare(g.get(("dspark", b), []), g.get(("dflash2", b), []))
        if c:
            se = f" +- {c['se']:.2f}" if c["se"] is not None else " (+- needs 2+ replies each)"
            z = f"  ({c['diff'] / c['se']:+.1f} SE)" if c["se"] else ""
            lines.append(f"  {b:9} {c['diff']:+.2f}{se} tok/round{z}   replies {c['nb']} vs {c['na']}   "
                         f"tok/s {acc.fmt(c['tok_s_b'], 1)} vs {acc.fmt(c['tok_s_a'], 1)}")
    if lines:
        print("\nDFlash 2 - DSpark (per-reply mean tokens per round, +- standard error):")
        print("\n".join(lines))
    assigned = [r for r in recs if r.get("assign") == "alternate"]
    if assigned:
        n2 = sum(1 for r in assigned if r["drafter"] == "dflash2")
        print(f"\nAlternate mode: {len(assigned)} replies drawn at random, {n2} DFlash 2 / {len(assigned) - n2} DSpark")


if __name__ == "__main__":
    main()
