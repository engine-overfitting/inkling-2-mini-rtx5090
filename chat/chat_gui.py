"""Desktop chat window for the Inkling engine (PySide6). Spawns the resident engine (examples/chat_server) and
talks to it over a line protocol; closing the window closes the engine's stdin, which ends it and frees the GPU.
Usage: chat_gui.py ENGINE_COMMAND [ARGS...]"""
import collections, os, queue, random, subprocess, sys, threading, time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontDatabase, QKeyEvent
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMenu, QPushButton,
                               QPlainTextEdit, QProgressBar, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget)

import accept_stats as acc
import chat_core as core

CAPACITY = core.CAPACITY
DRAFTER_NAMES = {"none": "none", "dspark": "DSpark", "dflash2": "DFlash 2", "alternate": "Alternate"}
REPLY_MAX, RESERVE, SLICE, TEMP = core.REPLY_MAX, core.RESERVE, core.SLICE, core.TEMP

C = dict(bg="#121418", panel="#1a1d23", card="#1c2027", border="#2a2f39", text="#e6e8ec", dim="#8a93a3",
         accent="#5b7cfa", user="#2d4fd0", code="#0f1115", err="#ff6b6b")


def pick(families, default):
    have = set(QFontDatabase.families())
    for f in families:
        if f in have:
            return f
    return default


SANS = MONO = "sans-serif"


def sheet():
    return f"""
    QWidget {{ color:{C['text']}; font-family:'{SANS}'; font-size:14px; }}
    #root, #chat {{ background:{C['bg']}; }}
    #bar {{ background:{C['panel']}; border-top:1px solid {C['border']}; }}
    #top {{ background:{C['panel']}; border-bottom:1px solid {C['border']}; }}
    QScrollArea {{ border:none; background:{C['bg']}; }}
    QScrollBar:vertical {{ background:{C['bg']}; width:10px; margin:0; }}
    QScrollBar::handle:vertical {{ background:{C['border']}; border-radius:5px; min-height:30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height:0; }}
    #user {{ background:{C['user']}; border-radius:14px; }}
    #user QLabel {{ color:white; }}
    #bot {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:14px; }}
    #chip {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:12px; }}
    #chipbad {{ background:#2a1c1f; border:1px solid #5a2a31; border-radius:12px; }}
    #input {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:14px; }}
    #input[drop="true"] {{ border:1px solid {C['accent']}; }}
    QPlainTextEdit {{ background:transparent; border:none; selection-background-color:{C['accent']}; }}
    QPushButton {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:9px; padding:6px 14px; }}
    QPushButton:hover {{ border-color:{C['accent']}; }}
    QPushButton:disabled {{ color:{C['dim']}; }}
    #send {{ background:{C['accent']}; border:none; color:white; font-weight:600; }}
    #send:disabled {{ background:{C['border']}; color:{C['dim']}; }}
    #send[stop="true"] {{ background:#8a3a43; }}
    QToolButton {{ background:transparent; border:none; color:{C['dim']}; padding:2px 0; font-size:13px; }}
    QToolButton:hover {{ color:{C['text']}; }}
    QComboBox {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:9px; padding:5px 10px; }}
    QComboBox QAbstractItemView {{ background:{C['card']}; border:1px solid {C['border']}; selection-background-color:{C['accent']}; }}
    #metrics {{ background:{C['bg']}; border-bottom:1px solid {C['border']}; }}
    #mk {{ color:{C['dim']}; font-size:11px; letter-spacing:1px; }}
    #mv {{ font-size:17px; font-weight:600; }}
    #mv[live="false"] {{ color:{C['dim']}; }}
    QProgressBar {{ background:{C['border']}; border:none; border-radius:2px; max-height:4px; min-height:4px; }}
    QProgressBar::chunk {{ background:{C['accent']}; border-radius:2px; }}
    #dim {{ color:{C['dim']}; font-size:12px; }}
    #warn {{ color:{C['err']}; font-size:12px; }}
    #tracker, #trkhost {{ background:{C['panel']}; border-bottom:1px solid {C['border']}; }}
    #trk {{ font-size:12px; }}
    #think {{ color:{C['dim']}; font-style:italic; font-size:13px; border-left:2px solid {C['border']}; padding-left:10px; }}
    """


def mklabel(text="", name=None):
    l = QLabel(text)
    l.setWordWrap(True)
    l.setTextFormat(Qt.RichText)
    l.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
    l.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)  # wrap to the available width
    if name:
        l.setObjectName(name)
    return l


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")


class Row(QWidget):
    """One chat row: a bubble with a maximum width fraction, aligned left or right."""
    def __init__(self, bubble, right):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        if right:
            h.addStretch(1)
        h.addWidget(bubble, 5 if right else 1)
        if not right:
            pass
        else:
            pass


class UserBubble(QFrame):
    def __init__(self, text, files):
        super().__init__()
        self.setObjectName("user")
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(4)
        for name, ntok in files:
            v.addWidget(mklabel(f"&#128206; {esc(name)} <span style='opacity:0.7'>({ntok:,} tokens)</span>"))
        if text:
            v.addWidget(mklabel(esc(text)))


class Segment:
    def __init__(self, kind, label):
        self.kind, self.label, self.ids, self.dirty = kind, label, [], False


class BotBubble(QFrame):
    def __init__(self, tok):
        super().__init__()
        self.tok = tok
        self.setObjectName("bot")
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(16, 12, 16, 12)
        self.v.setSpacing(6)
        self.segs = []
        self.cur = None
        self.status = mklabel("", "dim")
        self.v.addWidget(self.status)
        self.set_status("working &hellip;")

    def set_status(self, s):
        self.status.setText(s)
        self.status.setVisible(bool(s))

    def begin(self, kind):
        self.set_status("")
        seg = Segment(kind, mklabel())
        if kind == self.tok.THINK:
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(2)
            btn = QToolButton()
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            seg.label.setObjectName("think")
            seg.label.hide()
            seg.btn = btn
            btn.toggled.connect(lambda on, s=seg: (s.label.setVisible(on), self.refresh_btn(s)))
            bl.addWidget(btn, 0, Qt.AlignLeft)
            bl.addWidget(seg.label)
            self.v.addWidget(box)
            self.refresh_btn(seg)
        else:
            self.v.addWidget(seg.label)
        self.segs.append(seg)
        self.cur = seg
        return seg

    def refresh_btn(self, seg):
        n = len(seg.ids)
        seg.btn.setText(("▾ " if seg.btn.isChecked() else "▸ ") + f"Thinking…  ({n} tokens)")

    def flush(self):
        for s in self.segs:
            if s.dirty:
                s.dirty = False
                txt = self.tok.decode(s.ids).rstrip("�")
                if s.kind == self.tok.THINK:
                    s.label.setText(esc(txt))
                    self.refresh_btn(s)
                else:
                    s.label.setText(core.md_html(txt, dict(C, mono=f"'{MONO}'")))


class Composer(QPlainTextEdit):
    send = Signal()
    files = Signal(list)

    def __init__(self):
        super().__init__()
        self.setPlaceholderText("Message …  (drop files to attach)")
        self.document().setDocumentMargin(4)
        self.textChanged.connect(self.fit)
        self.fit()

    def fit(self):
        lines = min(max(self.document().blockCount(), 1), 8)
        h = self.fontMetrics().lineSpacing() * lines + 16
        self.setFixedHeight(int(h))

    def keyPressEvent(self, e: QKeyEvent):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and not (e.modifiers() & Qt.ShiftModifier):
            self.send.emit()
        else:
            super().keyPressEvent(e)

    def canInsertFromMimeData(self, m):
        return m.hasUrls() or super().canInsertFromMimeData(m)

    def insertFromMimeData(self, m):
        if m.hasUrls() and any(u.isLocalFile() for u in m.urls()):
            self.files.emit([u.toLocalFile() for u in m.urls() if u.isLocalFile()])
        else:
            self.insertPlainText(m.text())


class Window(QWidget):
    def __init__(self, engine_cmd):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle("Inkling chat")
        self.resize(980, 780)
        self.setMinimumSize(520, 420)
        self.setAcceptDrops(True)
        self.tok = core.Tok()
        self.q = queue.Queue()
        self.files = []  # [(name, text, ntokens)]
        self.ready = self.busy = self.ingesting = False
        self.engine_loaded = False
        self.startup_error = None
        self.first = True
        self.sent_effort = None
        self.close_ids = []
        self.ctx = 0
        self.pending = []
        self.sendt = 0.0
        self.last = ""
        self.bubble = None
        self.ev = collections.deque()  # engine timestamps (us) of the most recent generated tokens
        self.dec_first = self.dec_last = 0
        self.dec_n = 0
        self.pre_ms = self.pre_tok = 0.0
        self.pre_rate_cum = self.pre_rate_slice = 0.0
        self.mode = "idle"  # idle | prefill | decode
        self.fill_mode = False
        self.append_turn = False
        self.fill_off = 0  # char offset into the binder already fed to this chat
        self.fill_body = None
        # task chat-accept-tracker: drafters the engine loaded, the one it runs now, the window's choice, the tracker
        self.loaded, self.eng_drafter, self.eng_width = [], "none", 0
        self.reply = None
        self.rng = random.Random()
        self.session_recs = []
        self.all_recs = acc.read_log()
        self.identity = {"engine_cmd_bin": None}
        self.capacity = CAPACITY
        self.user_mode = os.environ.get("CHAT_DRAFTER_MODE", "") or None  # the user's Drafter choice (run.sh sets the start)
        self.build()
        self.engine_cmd = list(engine_cmd)
        self.proc = subprocess.Popen(engine_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=self.reader, daemon=True).start()
        self.set_status("Loading the model onto the GPU (about 30 s) …")
        self.t_poll = QTimer(self, interval=10, timeout=self.poll)
        self.t_poll.start()
        self.t_flush = QTimer(self, interval=40, timeout=self.flush)
        self.t_flush.start()
        self.t_meter = QTimer(self, interval=200, timeout=self.meter)
        self.t_meter.start()

    # ---- layout
    def build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        top = QFrame(objectName="top")
        th = QHBoxLayout(top)
        th.setContentsMargins(16, 10, 16, 10)
        title = QLabel("Inkling 2 Mini")
        title.setStyleSheet("font-weight:600; font-size:15px;")
        th.addWidget(title)
        th.addStretch(1)
        th.addWidget(QLabel("Thinking", objectName="dim"))
        self.effort = QComboBox()
        for n, v in core.EFFORT:
            self.effort.addItem(f"{n} ({v:g})", v)
        self.effort.setCurrentIndex(4)  # High = the chat template's default (0.9)
        self.effort.setToolTip("Thinking effort: the 'Thinking effort level' system message of the chat template.\n"
                               "Applies from your next message on.")
        self.effort.currentIndexChanged.connect(self.show_idle_status)
        th.addWidget(self.effort)
        th.addWidget(QLabel("Drafter", objectName="dim"))
        self.drafter = QComboBox()
        for key in ("none", "dspark", "dflash2", "alternate"):
            self.drafter.addItem(DRAFTER_NAMES[key], key)
        self.drafter.setToolTip("Speculative decoding: the drafter proposes, the model verifies every token exactly.\n"
                                "Only drafters the engine loaded at start can be chosen (run.sh --drafter dspark|dflash2|both).\n"
                                "Alternate: each reply uses DSpark or DFlash 2 at random (recorded), to compare them on your chats.")
        self.drafter.currentIndexChanged.connect(self.on_drafter)
        th.addWidget(self.drafter)
        self.b_track = QPushButton("Accept \u25be")
        self.b_track.setCheckable(True)
        self.b_track.setToolTip("Acceptance tracker: per-drafter tokens per round, acceptance by depth and tok/s,\n"
                                "for this session and all recorded use (.cache/chat/accept-log.jsonl)")
        self.b_track.toggled.connect(self.toggle_tracker)
        th.addWidget(self.b_track)
        self.b_fill = QPushButton("Fill context \u25be")
        self.b_fill.setToolTip("Append a long real document (the 950k-token binder) to this chat, to feel the speed at long context")
        menu = QMenu(self.b_fill)
        for label, n in (("256k tokens", 256_000), ("900k tokens", 900_000)):
            menu.addAction(label, lambda n=n: self.start_fill(n))
        menu.addAction("Custom \u2026", self.fill_custom)
        self.b_fill.setMenu(menu)
        th.addWidget(self.b_fill)
        self.b_new = QPushButton("New chat")
        self.b_new.clicked.connect(self.new_chat)
        th.addWidget(self.b_new)
        root.addWidget(top)

        mb = QFrame(objectName="metrics")
        mh = QHBoxLayout(mb)
        mh.setContentsMargins(16, 8, 16, 8)
        mh.setSpacing(28)
        def block(key, w=None):
            col = QVBoxLayout()
            col.setSpacing(0)
            col.addWidget(QLabel(key, objectName="mk"))
            v = QLabel("–", objectName="mv")
            col.addWidget(v)
            mh.addLayout(col)
            return v
        self.m_dec, self.m_pre, self.m_spec, self.m_ctx = block("DECODE"), block("PREFILL"), block("SPEC"), block("CONTEXT")
        self.m_bar = QProgressBar(textVisible=False, minimum=0, maximum=1000)
        cc = QVBoxLayout()
        cc.addStretch(1)
        cc.addWidget(self.m_bar)
        cc.addStretch(1)
        mh.addLayout(cc, 1)
        root.addWidget(mb)
        self.tracker = QScrollArea(widgetResizable=True, objectName="tracker")
        self.tracker.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.t_label = mklabel("", "trk")
        self.t_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.t_label.setWordWrap(False)
        tw = QWidget(objectName="trkhost")
        tv = QVBoxLayout(tw)
        tv.setContentsMargins(16, 8, 16, 8)
        tv.addWidget(self.t_label)
        tv.addStretch(1)
        self.tracker.setWidget(tw)
        self.tracker.setMaximumHeight(320)
        self.tracker.setMinimumHeight(220)
        self.tracker.hide()
        root.addWidget(self.tracker)

        self.scroll = QScrollArea(widgetResizable=True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        host = QWidget(objectName="chat")
        self.col = QVBoxLayout(host)
        self.col.setContentsMargins(24, 18, 24, 18)
        self.col.setSpacing(14)
        self.col.addStretch(1)
        self.scroll.setWidget(host)
        self.vbar = self.scroll.verticalScrollBar()
        self.vbar.rangeChanged.connect(self.stick)
        root.addWidget(self.scroll, 1)

        bar = QFrame(objectName="bar")
        bv = QVBoxLayout(bar)
        bv.setContentsMargins(16, 10, 16, 6)
        bv.setSpacing(6)
        self.warn = QLabel("", objectName="warn")
        self.warn.setWordWrap(True)
        self.warn.hide()
        bv.addWidget(self.warn)
        self.chips = QHBoxLayout()
        self.chips.setSpacing(6)
        self.chips.addStretch(1)
        bv.addLayout(self.chips)
        self.box = QFrame(objectName="input")
        bh = QHBoxLayout(self.box)
        bh.setContentsMargins(8, 4, 8, 4)
        self.b_attach = QPushButton("Attach")
        self.b_attach.clicked.connect(self.attach_dialog)
        bh.addWidget(self.b_attach, 0, Qt.AlignBottom)
        self.edit = Composer()
        self.edit.send.connect(self.on_send)
        self.edit.files.connect(self.add_files)
        bh.addWidget(self.edit, 1)
        self.b_send = QPushButton("Send", objectName="send")
        self.b_send.clicked.connect(self.on_send)
        bh.addWidget(self.b_send, 0, Qt.AlignBottom)
        bv.addWidget(self.box)
        self.stat = QLabel("", objectName="dim")
        self.stat.setWordWrap(True)
        bv.addWidget(self.stat)
        root.addWidget(bar)
        self.setStyleSheet(sheet())
        self.update_buttons()

    def stick(self, _lo, hi):
        if getattr(self, "follow", True):
            self.vbar.setValue(hi)

    # ---- status
    def effort_name(self):
        return self.effort.currentText().split(" ")[0].lower()

    def set_status(self, s):
        self.stat.setText(s)

    def show_idle_status(self):
        if self.ready and not self.busy:
            dr = f" · drafter: {self.drafter.currentText()}" if self.loaded else ""
            self.set_status(f"{self.last}context {self.ctx:,} / {self.capacity:,} tokens · thinking: {self.effort_name()}{dr}")

    def update_buttons(self):
        idle = self.ready and not self.busy
        self.b_new.setEnabled(idle)
        self.b_attach.setEnabled(idle)
        self.b_fill.setEnabled(idle)
        self.b_send.setEnabled(idle or (self.busy and (not self.ingesting or self.fill_mode)))
        self.b_send.setText("Stop" if self.busy else "Send")
        self.b_send.setProperty("stop", self.busy)
        self.b_send.style().unpolish(self.b_send)
        self.b_send.style().polish(self.b_send)

    # ---- attachments
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.box.setProperty("drop", True)
            self.box.style().unpolish(self.box)
            self.box.style().polish(self.box)

    def dragLeaveEvent(self, e):
        self.box.setProperty("drop", False)
        self.box.style().unpolish(self.box)
        self.box.style().polish(self.box)

    def dropEvent(self, e):
        self.dragLeaveEvent(e)
        self.add_files([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def attach_dialog(self):
        names, _ = QFileDialog.getOpenFileNames(self, "Attach files")
        if names:
            self.add_files(names)

    def add_files(self, paths):
        notes = []
        for p in paths:
            if os.path.isdir(p):
                notes.append(f"{os.path.basename(p)}: folders are not supported")
                continue
            name, text, err = core.read_attachment(p)
            if err:
                notes.append(f"{name}: {err}")
                continue
            n = self.tok.count(core.attachment_block(name, text))
            self.files.append((name, text, n))
        self.rebuild_chips()
        self.check_budget(notes)

    def rebuild_chips(self):
        while self.chips.count() > 1:
            it = self.chips.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        for i, (name, _t, n) in enumerate(self.files):
            chip = QFrame(objectName="chip")
            h = QHBoxLayout(chip)
            h.setContentsMargins(10, 3, 4, 3)
            h.setSpacing(4)
            h.addWidget(QLabel(f"\U0001F4CE {name}  ·  {n:,} tokens"))
            x = QToolButton()
            x.setText("✕")
            x.setCursor(Qt.PointingHandCursor)
            x.clicked.connect(lambda _=False, i=i: self.remove_file(i))
            h.addWidget(x)
            self.chips.insertWidget(self.chips.count() - 1, chip)

    def remove_file(self, i):
        del self.files[i]
        self.rebuild_chips()
        self.check_budget([])

    def check_budget(self, notes):
        total = sum(f[2] for f in self.files)
        room = self.capacity - self.ctx - RESERVE
        if total > room:
            notes.append(f"Attachments are {total:,} tokens but only {max(room, 0):,} fit in the remaining context; "
                         "remove some or start a New chat.")
        self.warn.setText("  ·  ".join(notes))
        self.warn.setVisible(bool(notes))

    # ---- engine I/O
    def reader(self):
        for line in self.proc.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put("EXIT")

    def cmd(self, s):
        try:
            self.proc.stdin.write(s + "\n")
            self.proc.stdin.flush()
        except Exception:
            pass

    def poll(self):
        n = 0
        try:
            while n < 400:
                self.handle(self.q.get_nowait())
                n += 1
        except queue.Empty:
            pass

    def meter(self):
        live_d, live_p = self.mode == "decode", self.mode == "prefill"
        if self.dec_n >= 2 and len(self.ev) >= 2:
            win = (self.ev[-1] - self.ev[0]) / 1e6
            inst = (len(self.ev) - 1) / win if win > 0 else 0
            avg = (self.dec_n - 1) / ((self.dec_last - self.dec_first) / 1e6)
            self.m_dec.setText(f"{inst:.0f} tok/s  <span style='font-size:12px;font-weight:400;color:{C['dim']}'>avg {avg:.0f}</span>")
        elif self.mode != "decode" and self.dec_n < 2:
            self.m_dec.setText("\u2013")
        if self.pre_tok:
            now = f"{self.pre_rate_slice:,.0f}" if live_p else f"{self.pre_rate_cum:,.0f}"
            self.m_pre.setText(f"{now} tok/s")
        r = self.reply
        if r and r.rounds:
            self.m_spec.setText(f"{r.live_tokens_per_round():.2f} tok/round  <span style='font-size:12px;font-weight:400;color:{C['dim']}'>"
                                f"{DRAFTER_NAMES.get(r.drafter, r.drafter)} w{r.width}</span>")
        elif not self.loaded:
            self.m_spec.setText("off")
        elif self.mode != "decode" and self.session_recs and self.session_recs[-1]["rounds"]:
            x = self.session_recs[-1]
            self.m_spec.setText(f"{x['tokens_per_round']:.2f} tok/round  <span style='font-size:12px;font-weight:400;color:{C['dim']}'>"
                                f"{DRAFTER_NAMES.get(x['drafter'], x['drafter'])} w{x['width']}</span>")
        for lab, live in ((self.m_dec, live_d), (self.m_pre, live_p), (self.m_spec, live_d and bool(r and r.rounds))):
            lab.setProperty("live", live)
            lab.style().unpolish(lab)
            lab.style().polish(lab)
        self.m_ctx.setText(f"{self.ctx:,}  <span style='font-size:12px;font-weight:400;color:{C['dim']}'>/ {self.capacity:,}</span>")
        self.m_bar.setValue(int(1000 * self.ctx / self.capacity))

    def flush(self):
        if self.bubble:
            self.bubble.flush()

    @staticmethod
    def field(l, k):
        for p in l.split():
            if p.startswith(k + "="):
                v = p[len(k) + 1:]
                return float(v) if "." in v else int(v)
        return 0

    def handle(self, l):
        if l.startswith(("OK append ", "OK reset ", "DONE ")):
            self.eng_width = int(acc.kv(l).get("width", self.eng_width))
        if l == "EXIT":
            self.ready = self.busy = False
            self.set_status(self.startup_error or "Engine process exited (see .cache/chat/gui.log). Close this window and start it again.")
            self.update_buttons()
        elif l.startswith("READY"):
            self.engine_loaded = True
            self.set_status("Engine loaded; preparing the system prompt …")
            self.cmd("append " + " ".join(map(str, self.tok.base)))
            self.phase = "append0"
        elif l.startswith("INFO"):
            self.on_info(l)
        elif l.startswith("OK drafter"):
            f = acc.kv(l)
            self.eng_drafter, self.eng_width = f.get("name", "none"), int(f.get("width", 0))
        elif l.startswith("R "):
            if self.reply:
                r = acc.kv(l)
                if not self.reply.rounds:
                    self.reply.width = int(r.get("w", 0))
                self.reply.round(r)
        elif l.startswith("OK append") and getattr(self, "phase", "") == "append0":
            self.cmd("base")
            self.phase = "base"
        elif l.startswith("OK base"):
            self.phase = ""
            self.ready = True
            self.ctx = self.field(l, "len")
            self.show_idle_status()
            self.update_buttons()
            spec = os.environ.get("CHAT_FILL", "").strip().lower()
            if spec:
                os.environ["CHAT_FILL"] = ""
                n = int(float(spec[:-1]) * (1000 if spec[-1] == "k" else 1_000_000)) if spec[-1] in "km" else int(spec)
                QTimer.singleShot(200, lambda: self.start_fill(n))
        elif l.startswith("OK reset"):
            self.ctx = self.field(l, "len")
            self.first, self.sent_effort, self.close_ids = True, None, []
            self.ready = True
            self.last = ""
            self.show_idle_status()
            self.update_buttons()
        elif l.startswith("OK append"):
            self.ingested += self.field(l, "computed")
            self.ctx = self.field(l, "len")
            ms, comp = self.field(l, "ms"), self.field(l, "computed")
            if comp and ms > 0:  # prefill rate from the engine's own wall time for this append
                self.pre_ms += ms
                self.pre_tok += comp
                self.pre_rate_slice = comp * 1000 / ms
                self.pre_rate_cum = self.pre_tok * 1000 / self.pre_ms
            dt = time.time() - self.ing_t0
            if self.fill_mode:
                if self.pending:
                    left = self.ing_total - self.ingested
                    eta = left / self.pre_rate_cum if self.pre_rate_cum else 0
                    self.set_status(f"Filling context: {self.ingested:,} / {self.ing_total:,} tokens \u00b7 "
                                    f"prefill {self.pre_rate_slice:,.0f} tok/s now, {self.pre_rate_cum:,.0f} avg \u00b7 "
                                    f"ETA ~{int(eta // 60)}:{int(eta % 60):02d} (the rate falls as context grows)")
                    self.send_slice()
                else:
                    self.finish_fill(dt)
            elif self.pending:
                self.set_status(f"Reading your message: {self.ingested:,} / {self.ing_total:,} tokens "
                                f"({self.ingested / max(dt, 1e-3):,.0f} tok/s) · context {self.ctx:,} / {self.capacity:,}")
                self.send_slice()
            else:
                self.ingesting = False
                self.ing_rate = self.ingested / max(dt, 1e-3)
                self.start_gen()
        elif l.startswith("T "):
            p = l.split()
            if self.reply:
                self.reply.token(int(p[2]))
            self.token(int(p[1]), int(p[2]), int(p[3]))
        elif l.startswith("DONE"):
            self.done(l)
        elif l.startswith("ERR") and not self.engine_loaded:
            self.startup_error = l[4:]
            self.set_status(self.startup_error)
        elif l.startswith("ERR"):
            self.err(l[4:])

    def err(self, msg):
        if self.bubble:
            self.bubble.set_status(f"<span style='color:{C['err']}'>engine error: {esc(msg)}</span>")
        self.busy = self.ingesting = False
        self.mode = "idle"
        self.pending = []
        self.reply = None
        self.ready = True
        self.set_status("error: " + msg)
        self.update_buttons()

    # ---- send / receive
    def add_row(self, w, right):
        self.col.insertWidget(self.col.count() - 1, Row(w, right))
        self.follow = True

    def fill_custom(self):
        n, ok = QInputDialog.getInt(self, "Fill context", "Target context length in tokens:", 128_000, 1_000, self.capacity - 4096, 1_000)
        if ok:
            self.start_fill(n)

    def start_fill(self, target):
        """Append the next part of the binder as one well-formed user turn so that the context reaches `target` tokens."""
        if not self.ready or self.busy:
            return
        if self.fill_body is None:
            try:
                self.fill_body = core.binder_body()
            except (OSError, UnicodeError) as error:
                self.warn.setText(str(error))
                self.warn.show()
                return
        first = self.first
        need = target - self.ctx
        if need < 2000:
            self.warn.setText(f"Context is already {self.ctx:,} tokens; pick a larger target.")
            self.warn.show()
            return
        if self.fill_off >= len(self.fill_body):
            self.warn.setText("The whole binder (about 950k tokens) is already in this chat.")
            self.warn.show()
            return
        self.warn.hide()
        eff = self.effort.currentData()
        pre = list(self.close_ids)
        if self.sent_effort != eff:
            pre += self.tok.effort_block(eff)
        a, z = core.affixes(self.tok, first)
        intro, body, off = core.prepare_fill(self.tok, self.fill_body, self.fill_off, need - len(pre) - len(a) - len(z), first)
        head = pre + a + intro + body
        self.fill_off, self.first, self.sent_effort, self.close_ids = off, False, eff, []
        self.fill_start_ctx = self.ctx
        self.add_row(UserBubble(f"\U0001F4DA binder: {len(body):,} tokens of documentation "
                                f"(part {'1' if first else 'next'}; characters {self.fill_off - 0:,} of {len(self.fill_body):,})", []), True)
        self.pending = [head[i:i + SLICE] for i in range(0, len(head), SLICE)] + [z]
        self.ingested, self.ing_total, self.ing_t0 = 0, len(head) + len(z), time.time()
        self.pre_ms = self.pre_tok = 0.0
        self.fill_mode = self.busy = self.ingesting = True
        self.mode = "prefill"
        self.update_buttons()
        self.send_slice()

    def finish_fill(self, dt):
        self.fill_mode = self.busy = self.ingesting = False
        self.mode = "idle"
        self.last = (f"filled {self.ingested:,} tokens in {dt:.0f} s ({self.pre_rate_cum:,.0f} tok/s avg prefill) \u00b7 ")
        self.update_buttons()
        self.show_idle_status()
        self.set_status(self.stat.text() + "  \u2014 ask a question about the documents")

    def on_send(self):
        if self.busy:
            if self.fill_mode:
                self.pending = self.pending[-1:]  # keep only the closing token of the filler turn: stays well formed
                self.set_status("Stopping the fill after the current slice \u2026")
            elif not self.ingesting:
                self.cmd("stop")
            return
        if not self.ready:
            return
        text = self.edit.toPlainText().strip()
        if not text and not self.files:
            return
        eff = self.effort.currentData()
        body = "".join(core.attachment_block(n, t) for n, t, _ in self.files) + text
        delta = core.build_delta(self.tok, self.first, self.sent_effort, eff, self.close_ids, body)
        room = self.capacity - self.ctx - RESERVE
        if len(delta) > room:
            self.warn.setText(f"This message is {len(delta):,} tokens but only {max(room, 0):,} fit in the remaining "
                              f"context ({self.ctx:,} / {self.capacity:,} used). Shorten it, remove attachments or start a New chat.")
            self.warn.show()
            return
        self.warn.hide()
        self.edit.clear()
        self.add_row(UserBubble(text, [(n, k) for n, _, k in self.files]), True)
        self.files = []
        self.rebuild_chips()
        self.bubble = BotBubble(self.tok)
        self.add_row(self.bubble, False)
        self.first, self.sent_effort, self.close_ids = False, eff, []
        self.reply_t0 = self.sendt = time.time()
        self.got_first = False
        self.ids_seen = []
        self.kind = None
        self.pending = [delta[i:i + SLICE] for i in range(0, len(delta), SLICE)]
        self.ingested, self.ing_total, self.ing_t0, self.ing_rate = 0, len(delta), time.time(), 0
        self.busy = True
        self.mode = "prefill"
        self.pre_ms = self.pre_tok = 0.0
        self.ev.clear()
        self.dec_n = 0
        self.ingesting = len(delta) > SLICE
        self.update_buttons()
        self.set_status("Reading your message …")
        self.send_slice(begins_turn=True)

    def send_slice(self, begins_turn=False):
        command = "append_turn " if self.append_turn and begins_turn else "append "
        self.cmd(command + " ".join(map(str, self.pending.pop(0))))

    def choose_drafter(self):
        """(drafter, assignment) for the next reply. Alternate draws uniformly among the loaded speculative drafters."""
        want = self.drafter.currentData()
        if want == "alternate":
            pool = [d for d in ("dspark", "dflash2") if d in self.loaded]
            if len(pool) >= 2:
                return self.rng.choice(pool), "alternate"
            want = pool[0] if pool else "none"
        return (want if want == "none" or want in self.loaded else "none"), "fixed"

    def start_gen(self):
        room = self.capacity - self.ctx - 1
        d, assign = self.choose_drafter()
        if self.loaded and d != self.eng_drafter:
            self.cmd(f"drafter {d}")  # processed in order before the gen below
            self.eng_drafter = d
        self.reply = acc.Reply(d, self.eng_width if d != "none" else 0, self.ctx, self.effort.currentData(), assign)
        self.update_buttons()
        self.mode = "decode"
        self.set_status("Generating …")
        self.cmd(f"gen {min(REPLY_MAX, max(room, 1))} {random.randrange(1 << 31)} {TEMP} {self.tok.EOS}")

    def token(self, i, us, length):
        T = self.tok
        self.ids_seen.append(i)
        self.ctx = length
        if self.dec_n == 0:
            self.dec_first = us
        self.dec_last = us
        self.dec_n += 1
        self.ev.append(us)
        while len(self.ev) > 2 and us - self.ev[0] > 800_000:
            self.ev.popleft()
        if not self.got_first:
            self.got_first = True
            self.ttft = time.time() - self.sendt
        b = self.bubble
        self.follow = self.vbar.value() >= self.vbar.maximum() - 40
        if i == T.EOS:
            return
        if i == T.MODEL:
            self.kind = None
            return
        if self.kind is None and i in (T.TEXT, T.THINK):
            self.kind = i
            b.begin(i)
            return
        if i == T.END:
            self.kind = None
            return
        if self.kind is None:  # visible text without a block header
            self.kind = T.TEXT
            b.begin(T.TEXT)
        b.cur.ids.append(i)
        b.cur.dirty = True

    def done(self, l):
        n, rest = self.field(l, "n"), self.field(l, "rest_ms")
        self.ctx = self.field(l, "len")
        reason = l.split("reason=")[1].split()[0]
        ids = self.ids_seen
        self.close_ids = core.close_ids_after(self.tok, reason, ids)
        self.bubble.flush()
        spec = ""
        if self.reply:
            rec = self.reply.record(l, self.identity_for(self.reply.drafter))
            self.reply = None
            self.session_recs.append(rec)
            self.all_recs.append(rec)
            try:
                acc.append_log(rec)
            except OSError as e:
                self.warn.setText(f"accept log not written: {e}"); self.warn.show()
            if rec["rounds"]:
                spec = f", {DRAFTER_NAMES.get(rec['drafter'], rec['drafter'])} {rec['tokens_per_round']:.2f} tok/round"
            self.refresh_tracker()
        if not self.bubble.segs:
            self.bubble.set_status("(empty reply)")
        think = sum(len(s.ids) for s in self.bubble.segs if s.kind == self.tok.THINK)
        rate = f"{(n - 1) * 1000 / rest:.0f} tok/s" if rest > 0 else "n/a"
        self.last = (f"last reply: {n} tokens ({think} thinking), {rate}{spec}, first token {self.ttft:.1f} s"
                     f"{'' if reason == 'eos' else ' [' + reason + ']'} · ")
        self.busy = False
        self.mode = "idle"
        self.bubble = None
        self.update_buttons()
        self.show_idle_status()
        self.check_budget([])

    # ---- drafters and the acceptance tracker (task chat-accept-tracker)
    def on_info(self, l):
        f = acc.kv(l)
        if "append_turn" in f:
            self.append_turn = f["append_turn"] == "1"
        if "drafters" in f:
            self.loaded = [] if f["drafters"] == "none" else f["drafters"].split(",")
            self.eng_drafter, self.eng_width = f.get("active", "none"), int(f.get("width", 0))
            # drafters live in arena room the session does not need yet; the engine unloads them before the session
            # needs it, so the capacity does not change with them
            m = self.drafter.model()
            for i in range(self.drafter.count()):
                key = self.drafter.itemData(i)
                ok = key == "none" or key in self.loaded or (key == "alternate" and len(self.loaded) >= 2)
                m.item(i).setEnabled(ok)
            # the window's choice: the start-up mode (run.sh: Alternate when both drafters are loaded) the first time,
            # then whatever the user picked, as long as it is available; else the engine's active drafter
            want = self.user_mode
            ok = lambda k: k == "none" or k in self.loaded or (k == "alternate" and len(self.loaded) >= 2)
            pick = want if want and ok(want) else (self.eng_drafter if self.eng_drafter in self.loaded else "none")
            self.drafter.blockSignals(True)
            self.drafter.setCurrentIndex(self.drafter.findData(pick))
            self.drafter.blockSignals(False)
            self.drafter.setEnabled(bool(self.loaded))
            self.engine_info = f
            threading.Thread(target=self.compute_identity, daemon=True).start()
            self.refresh_tracker()
        if "notice" in f:
            self.warn.setText("engine: " + f["notice"].replace("_", " ")); self.warn.show()

    def on_drafter(self, _i):
        key = self.drafter.currentData()
        self.user_mode = key
        if key not in ("none",) and key != "alternate" and key not in self.loaded:
            self.warn.setText(f"{DRAFTER_NAMES[key]} is not loaded in this engine (start with run.sh --drafter {key})"); self.warn.show()
        self.show_idle_status()

    def compute_identity(self):
        """Engine commit and binary digest, drafter weight digests (numbers only; cached by path, size and mtime)."""
        cmd = self.engine_cmd
        binp = cmd[cmd.index("--") + 1] if "--" in cmd else cmd[0]
        ident = {"engine_commit": os.environ.get("CHAT_ENGINE_COMMIT") or self.git_head(), "engine_bin_sha256": None}
        try:
            ident["engine_bin_sha256"] = acc.file_sha256(binp)
        except OSError:
            pass
        snap = Path(os.environ.get("INKLING_SNAPSHOT", "."))
        ws = Path(os.environ.get("WS", "."))
        sha = {}
        if "dspark" in self.loaded:
            sha["dspark"] = f"mtp:{acc.file_sha256(snap / 'mtp.safetensors')},fold:{os.environ.get('DSPARK_READOUT_FOLD_SHA256', '?')}"
        if "dflash2" in self.loaded:
            p = os.environ.get("CHAT_DFLASH2", str(ws / "weights/dflash2/model.safetensors"))
            sha["dflash2"] = acc.file_sha256(p)
        ident["drafter_sha256"] = sha
        self.identity = ident

    @staticmethod
    def git_head():
        try:
            return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short=12", "HEAD"],
                                  capture_output=True, text=True, timeout=5).stdout.strip() or None
        except Exception:
            return None

    def identity_for(self, drafter):
        i = dict(self.identity)
        sha = i.pop("drafter_sha256", {}) or {}
        i["drafter_weights_sha256"] = sha.get(drafter)
        i.pop("engine_cmd_bin", None)
        return i

    def toggle_tracker(self, on):
        self.tracker.setVisible(on)
        self.b_track.setText("Accept \u25b4" if on else "Accept \u25be")
        if on:
            self.refresh_tracker()

    def tracker_html(self):
        d = C["dim"]
        def table(recs, title):
            rows = acc.table_rows(recs)
            if not rows:
                return f"<p><b>{title}</b> <span style='color:{d}'>&mdash; no replies yet</span></p>"
            h = [f"<p><b>{title}</b></p><table cellspacing='0' cellpadding='3'>",
                 "<tr>" + "".join(f"<td style='color:{d}'>{x}</td>" for x in
                                  ("drafter", "context", "phase", "replies", "rounds", "copy rounds", "tok/round", "mean &plusmn; sd", "tok/s",
                                   "accept by depth 1&hellip;7")) + "</tr>"]
            for r in rows:
                sub = r["phase"] != "all"
                st = f" style='color:{d}'" if sub else ""
                ms = "&ndash;" if r["tpr_mean"] is None else f"{r['tpr_mean']:.2f}" + ("" if r["tpr_sd"] is None else f" &plusmn; {r['tpr_sd']:.2f}")
                dep = " ".join(f"{x:.2f}" for x in r["accept_depth"] if x is not None)
                h.append(f"<tr{st}><td>{'' if sub else DRAFTER_NAMES.get(r['drafter'], r['drafter'])}</td>"
                         f"<td>{'' if sub else esc(r['bucket'])}</td><td>{r['phase']}</td><td align='right'>{r['replies']}</td>"
                         f"<td align='right'>{r['rounds']}</td><td align='right'>{r['copy_rounds']}</td><td align='right'>{acc.fmt(r['tpr_pooled'])}</td>"
                         f"<td align='right'>{ms}</td><td align='right'>{acc.fmt(r['tok_s'] if not sub else None, 1)}</td>"
                         f"<td>{dep}</td></tr>")
            h.append("</table>")
            g = acc.groups(recs)
            for b in [b for b, _ in acc.BUCKETS] + ["all"]:
                c = acc.compare(g.get(("dspark", b), []), g.get(("dflash2", b), []))
                if c:
                    se = f" &plusmn; {c['se']:.2f}" if c["se"] is not None else ""
                    h.append(f"<p style='color:{d}'>DFlash 2 &minus; DSpark, context {esc(b)}: {c['diff']:+.2f}{se} tok/round "
                             f"({c['nb']} vs {c['na']} replies); tok/s {acc.fmt(c['tok_s_b'], 1)} vs {acc.fmt(c['tok_s_a'], 1)}</p>")
            return "".join(h)
        first = self.all_recs[0]["ts"][:10] if self.all_recs else ""
        return (table(self.session_recs, "This session") +
                table(self.all_recs, f"All recorded use ({len(self.all_recs)} replies{' since ' + first if first else ''})"))

    def refresh_tracker(self):
        if self.tracker.isVisible():
            self.t_label.setText(self.tracker_html())

    def new_chat(self):
        if self.busy or not self.ready:
            return
        while self.col.count() > 1:
            it = self.col.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.files = []
        self.fill_off = 0
        self.rebuild_chips()
        self.warn.hide()
        self.ready = False
        self.update_buttons()
        self.cmd("reset")

    def closeEvent(self, e):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.terminate()
        e.accept()


def main():
    global SANS, MONO
    app = QApplication(sys.argv[:1])
    SANS = pick(["Ubuntu", "Noto Sans", "DejaVu Sans"], "sans-serif")
    MONO = pick(["Ubuntu Mono", "Noto Sans Mono", "DejaVu Sans Mono"], "monospace")
    app.setFont(QFont(SANS, 11))
    w = Window(sys.argv[1:])
    w.show()
    if os.environ.get("CHAT_SHOT"):
        w.shot_hook = True
    return app, w


if __name__ == "__main__":
    app, w = main()
    sys.exit(app.exec())
