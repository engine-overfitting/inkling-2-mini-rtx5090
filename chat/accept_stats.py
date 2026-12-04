"""Acceptance tracker (task chat-accept-tracker): per-reply records from the engine's round events, the persistent
numbers-only log, and the tables shown in the window and printed by accept_report.py. No Qt imports.

A record never holds text or token ids: only counts, timings, the drafter, the context length and identities
(engine commit, binary and drafter-weight digests)."""
import hashlib, json, math, os, time
from pathlib import Path

DEFAULT_LOG = Path(os.environ.get("WS", Path(__file__).resolve().parents[1])) / ".cache/chat/accept-log.jsonl"


def log_path():
    """$CHAT_ACCEPT_LOG (tests) or the workspace's .cache/chat/accept-log.jsonl; read at each use."""
    return Path(os.environ.get("CHAT_ACCEPT_LOG") or DEFAULT_LOG)
MAXW = 7
# context buckets at the start of the reply (task text): <= 8k, 8k-64k, 64k-270k, > 270k
BUCKETS = [("<=8k", 8192), ("8k-64k", 65536), ("64k-270k", 270000), (">270k", None)]
PHASES = ["thinking", "answer", "other"]
PH_CODE = {"1": "thinking", "2": "answer", "0": "other"}


def bucket(ctx):
    for name, hi in BUCKETS:
        if hi is None or ctx <= hi:
            return name
    return BUCKETS[-1][0]


def _phase_blank():
    return {"rounds": 0, "spec_rounds": 0, "tokens": 0, "sub": 0, "acc": 0, "depth_tried": [0] * MAXW, "depth_acc": [0] * MAXW,
            "draft_ms": 0.0, "verify_ms": 0.0, "copy_rounds": 0}


def kv(line):
    """`KEY a=1 b=x` -> {'a': '1', 'b': 'x'}"""
    return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)


class Reply:
    """Built from one reply's engine events: the R lines (one per verify round) and the DONE line."""

    def __init__(self, drafter, width, ctx_start, effort, assign):
        self.drafter, self.width, self.ctx_start, self.effort, self.assign = drafter, width, ctx_start, effort, assign
        self.ph = {p: _phase_blank() for p in PHASES}
        self.rounds = self.spec_rounds = self.sub = self.acc = self.committed = 0
        # task copy-proposer-e2e: copy rounds (kind 3: a chain copied from the session log, no draft) counted apart,
        # as the engine's DONE line does; sub / acc / depth stay drafter rounds only
        self.copy_rounds = self.copy_sub = self.copy_acc = 0
        self.draft_ms = self.verify_ms = 0.0
        self.depth_tried, self.depth_acc = [0] * MAXW, [0] * MAXW
        self.n = 0
        self.t_first = self.t_last = None  # engine us of the first / last token

    def round(self, r):
        """r: dict of an R line (strings)."""
        k, v, a, n = int(r["k"]), int(r["v"]), int(r["a"]), int(r["n"])
        dms, vms = float(r["dms"]), float(r["vms"])
        p = self.ph[PH_CODE.get(r.get("ph", "0"), "other")]
        self.rounds += 1; self.committed += n; self.draft_ms += dms; self.verify_ms += vms
        p["rounds"] += 1; p["tokens"] += n; p["draft_ms"] += dms; p["verify_ms"] += vms
        if r.get("kind", "0") == "3":
            self.copy_rounds += 1; self.copy_sub += k; self.copy_acc += a
            p["copy_rounds"] = p.get("copy_rounds", 0) + 1
            return
        self.sub += k; self.acc += a; p["sub"] += k; p["acc"] += a
        if r.get("kind", "0") == "0" and k > 0:
            self.spec_rounds += 1; p["spec_rounds"] += 1
            # depth j (1-based) is reached when the first j-1 drafts were accepted and j <= verified; accepted at j when a >= j
            for j in range(1, min(a + 1, v) + 1):
                self.depth_tried[j - 1] += 1; p["depth_tried"][j - 1] += 1
            for j in range(1, a + 1):
                self.depth_acc[j - 1] += 1; p["depth_acc"][j - 1] += 1

    def token(self, us):
        self.n += 1
        if self.t_first is None:
            self.t_first = us
        self.t_last = us

    def live_tokens_per_round(self):
        return self.committed / self.rounds if self.rounds else None

    def record(self, done, identity):
        d = kv(done)
        n, rest = int(d.get("n", self.n)), float(d.get("rest_ms", 0))
        rec = {"v": 1, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "drafter": self.drafter, "width": self.width, "assign": self.assign,
               "ctx_start": self.ctx_start, "bucket": bucket(self.ctx_start), "n": n, "reason": d.get("reason", ""),
               "rounds": self.rounds, "spec_rounds": self.spec_rounds, "sub": self.sub, "acc": self.acc,
               "copy_rounds": self.copy_rounds, "copy_sub": self.copy_sub, "copy_acc": self.copy_acc,
               "tokens_per_round": round((n - 1) / self.rounds, 4) if self.rounds else None,
               "depth_tried": self.depth_tried, "depth_acc": self.depth_acc,
               "draft_ms": round(self.draft_ms, 3), "verify_ms": round(self.verify_ms, 3), "rest_ms": rest,
               "tok_s": round((n - 1) * 1000 / rest, 2) if rest > 0 and n > 1 else None,
               "effort": self.effort,
               "phases": {q: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for q, x in self.ph.items()},
               # the engine's own counters (DONE line) next to the sums of its round events: the check that they agree
               "engine_counters": {k: (float(d[k]) if "ms" in k else int(d[k])) for k in ("rounds", "spec_rounds", "sub", "acc", "draft_ms", "verify_ms", "copy_rounds", "copy_sub", "copy_acc") if k in d}}
        rec.update(identity)
        return rec


def append_log(rec, path=None):
    path = Path(path or log_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def read_log(path=None):
    path = Path(path or log_path())
    out = []
    if path.exists():
        for l in path.read_text().splitlines():
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


# ---- identities
def file_sha256(path, cache=None):
    """sha256 of a file, cached by (path, size, mtime) in .cache/chat/sha-cache.json. HF blob names are their sha256."""
    p = Path(path)
    if not p.exists():
        return None
    real = p.resolve()
    if len(real.name) == 64 and all(c in "0123456789abcdef" for c in real.name):
        return real.name
    cache = Path(cache or DEFAULT_LOG.parent / "sha-cache.json")
    st = real.stat()
    key = f"{real}:{st.st_size}:{int(st.st_mtime)}"
    try:
        c = json.loads(cache.read_text())
    except (OSError, ValueError):
        c = {}
    if key in c:
        return c[key]
    h = hashlib.sha256()
    with open(real, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    c[key] = h.hexdigest()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(c))
    return c[key]


# ---- aggregation
def _sum_lists(a, b):
    return [x + y for x, y in zip(a, b)]


def aggregate(recs, phase=None):
    """Totals over records (all phases, or one). tokens per round: pooled (sum committed / sum rounds) and the mean and
    sd across replies (each reply's own tokens per round); acceptance by depth pooled; tok/s pooled over replies."""
    g = {"replies": 0, "rounds": 0, "copy_rounds": 0, "tokens": 0, "depth_tried": [0] * MAXW, "depth_acc": [0] * MAXW, "tpr": [],
         "draft_ms": 0.0, "verify_ms": 0.0, "dec_tokens": 0, "rest_ms": 0.0}
    for r in recs:
        if phase:
            p = r["phases"][phase]
            rounds, toks = p["rounds"], p["tokens"]
            dt, da = p["depth_tried"], p["depth_acc"]
            dms, vms = p["draft_ms"], p["verify_ms"]
        else:
            rounds, toks = r["rounds"], sum(r["phases"][q]["tokens"] for q in PHASES)
            dt, da, dms, vms = r["depth_tried"], r["depth_acc"], r["draft_ms"], r["verify_ms"]
        if rounds == 0 and r["drafter"] != "none":
            continue
        g["replies"] += 1; g["rounds"] += rounds; g["tokens"] += toks
        g["copy_rounds"] += (r["phases"][phase].get("copy_rounds", 0) if phase else r.get("copy_rounds", 0))
        g["depth_tried"] = _sum_lists(g["depth_tried"], dt); g["depth_acc"] = _sum_lists(g["depth_acc"], da)
        g["draft_ms"] += dms; g["verify_ms"] += vms
        if rounds:
            g["tpr"].append(toks / rounds)
        if not phase and r.get("tok_s") and r["n"] > 1:
            g["dec_tokens"] += r["n"] - 1; g["rest_ms"] += r["rest_ms"]
    t = g["tpr"]
    g["tpr_pooled"] = g["tokens"] / g["rounds"] if g["rounds"] else None
    g["tpr_mean"] = sum(t) / len(t) if t else None
    g["tpr_sd"] = math.sqrt(sum((x - g["tpr_mean"]) ** 2 for x in t) / (len(t) - 1)) if len(t) > 1 else None
    g["accept_depth"] = [a / n if n else None for a, n in zip(g["depth_acc"], g["depth_tried"])]
    g["tok_s"] = g["dec_tokens"] * 1000 / g["rest_ms"] if g["rest_ms"] else None
    return g


def groups(recs):
    """{(drafter, bucket): [records]} plus (drafter, 'all')."""
    out = {}
    for r in recs:
        out.setdefault((r["drafter"], r["bucket"]), []).append(r)
        out.setdefault((r["drafter"], "all"), []).append(r)
    return out


def compare(a_recs, b_recs):
    """Difference of mean tokens per round (b - a) across replies with its standard error, and the tok/s ratio."""
    A, B = aggregate(a_recs), aggregate(b_recs)
    if A["tpr_mean"] is None or B["tpr_mean"] is None:
        return None
    na, nb = len(A["tpr"]), len(B["tpr"])
    se = math.sqrt((A["tpr_sd"] or 0) ** 2 / na + (B["tpr_sd"] or 0) ** 2 / nb) if na > 1 and nb > 1 else None
    return {"diff": B["tpr_mean"] - A["tpr_mean"], "se": se, "na": na, "nb": nb,
            "tok_s_a": A["tok_s"], "tok_s_b": B["tok_s"]}


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def table_rows(recs):
    """Rows for the window panel and the report: one per (drafter, bucket, phase-or-all) with data."""
    rows = []
    order = {"none": 9, "dspark": 0, "dflash2": 1}
    g = groups(recs)
    bidx = [b for b, _ in BUCKETS] + ["all"]
    for (dr, bk) in sorted(g, key=lambda k: (order.get(k[0], 5), k[0], bidx.index(k[1]))):
        if bk == "all" and sum(1 for (d2, b2) in g if d2 == dr and b2 != "all") < 2:
            continue  # one bucket only: the "all" rows would repeat it
        rs = g[(dr, bk)]
        for ph in [None] + ([] if dr == "none" else PHASES):
            a = aggregate(rs, ph)
            if a["replies"] == 0 or (ph and a["rounds"] == 0):
                continue
            rows.append({"drafter": dr, "bucket": bk, "phase": ph or "all", **a})
    return rows


def text_table(recs):
    rows = table_rows(recs)
    hdr = f"{'drafter':8} {'context':9} {'phase':8} {'replies':>7} {'rounds':>7} {'copy':>5} {'tok/round':>9} {'mean+-sd':>13} {'tok/s':>7}  accept by depth 1..7"
    out = [hdr, "-" * len(hdr)]
    for r in rows:
        ms = "-" if r["tpr_mean"] is None else f"{r['tpr_mean']:.2f}" + ("" if r["tpr_sd"] is None else f"+-{r['tpr_sd']:.2f}")
        dep = " ".join(fmt(x) for x in r["accept_depth"] if x is not None)
        out.append(f"{r['drafter']:8} {r['bucket']:9} {r['phase']:8} {r['replies']:7d} {r['rounds']:7d} {r['copy_rounds']:5d} {fmt(r['tpr_pooled']):>9} {ms:>13} "
                   f"{fmt(r['tok_s'] if r['phase'] == 'all' else None, 1):>7}  {dep}")
    return "\n".join(out)


def counters_match(rec):
    """The tracker's sums of the round events against the engine's own DONE counters: counts exactly, ms within the
    print rounding of the R lines (0.0005 ms per round) and of DONE (0.005 ms). Returns (ok, mine, engine)."""
    e = rec.get("engine_counters") or {}
    mine = {"rounds": rec["rounds"], "spec_rounds": rec["spec_rounds"], "sub": rec["sub"], "acc": rec["acc"],
            "draft_ms": rec["draft_ms"], "verify_ms": rec["verify_ms"],
            "copy_rounds": rec.get("copy_rounds", 0), "copy_sub": rec.get("copy_sub", 0), "copy_acc": rec.get("copy_acc", 0)}
    if not e:
        return rec["rounds"] == 0, mine, e
    tol = 0.0005 * max(rec["rounds"], 1) + 0.006
    ok = all(mine[k] == e[k] for k in ("rounds", "spec_rounds", "sub", "acc", "copy_rounds", "copy_sub", "copy_acc") if k in e) and \
        all(abs(mine[k] - e[k]) <= tol for k in ("draft_ms", "verify_ms"))
    return ok, mine, e
