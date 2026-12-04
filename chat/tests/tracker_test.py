"""Stub-engine GUI test of the acceptance tracker (task chat-accept-tracker): three replies in Alternate mode, then checks
(1) every reply's tracker numbers equal the engine's own DONE counters, (2) the log lines hold numbers only (no text, no
token ids), (3) the panel shows both drafters; saves screenshots. Usage: python tracker_test.py OUT_DIR"""
import json, os, sys
from pathlib import Path
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
log = out / "accept-log.jsonl"
if log.exists():
    log.unlink()
os.environ["CHAT_ACCEPT_LOG"] = str(log)
os.environ.setdefault("STUB_DRAFTERS", "dspark,dflash2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QTimer
import chat_gui as g
stub = str(Path(__file__).with_name("stub_engine.py"))
sys.argv = [sys.argv[0], sys.executable, stub]
app, w = g.main()
fails = []
msgs = ["Write a Fibonacci helper.", "Again, please.", "One more time.", "And a last one."]
state = {"i": 0, "sent": False}

def tick():
    if not w.ready or w.busy:
        return
    if state["i"] == 0 and not state["sent"]:
        w.drafter.setCurrentIndex(w.drafter.findData("alternate"))
        w.b_track.setChecked(True)
    if state["i"] < len(msgs):
        w.edit.setPlainText(msgs[state["i"]]); w.on_send(); state["i"] += 1
        return
    t.stop()
    check()

def check():
    recs = [json.loads(l) for l in log.read_text().splitlines()]
    if len(recs) != len(msgs):
        fails.append(f"{len(recs)} log lines, expected {len(msgs)}")
    for r in recs:
        ok, mine, theirs = g.acc.counters_match(r)
        if not ok:
            fails.append(f"tracker {mine} != engine {theirs}")
        if r["assign"] != "alternate" or r["drafter"] not in ("dspark", "dflash2"):
            fails.append(f"assignment {r['assign']} {r['drafter']}")
        # numbers only: every string field is from a fixed set, every list is a 7-entry depth histogram
        def walk(x, path):
            if isinstance(x, str) and path not in ("ts", "drafter", "assign", "bucket", "reason", "engine_commit", "engine_bin_sha256", "drafter_weights_sha256"):
                fails.append(f"string field {path}={x[:40]}")
            if isinstance(x, list) and len(x) != 7:
                fails.append(f"list field {path} of length {len(x)}")
            if isinstance(x, dict):
                for k, v in x.items():
                    walk(v, k)
            if isinstance(x, list):
                for v in x:
                    walk(v, path)
        walk(r, "")
    html = w.tracker_html()
    for need in ("DSpark", "This session", "All recorded use", "accept by depth"):
        if need not in html:
            fails.append(f"panel lacks {need}")
    w.resize(1100, 820)
    QTimer.singleShot(300, finish)

def finish():
    w.grab().save(str(out / "tracker.png"))
    (out / "panel.html").write_text(w.tracker_html())
    print("drafters per reply:", [json.loads(l)["drafter"] for l in log.read_text().splitlines()])
    print("FAIL" if fails else "PASS", *fails, sep="\n  ")
    w.close(); app.quit()

t = QTimer(interval=200, timeout=tick); t.start()
QTimer.singleShot(60000, lambda: (fails.append("timeout"), finish()))
app.exec()
sys.exit(1 if fails else 0)
