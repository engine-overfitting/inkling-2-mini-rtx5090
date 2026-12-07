"""Tokenization, chat framing and file handling for the chat window (no GUI imports)."""
import html, importlib.util, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAP = Path(os.environ["INKLING_SNAPSHOT"])
SYSTEM = "You are a helpful assistant. Answer clearly and concisely in the user's language."
# The checkpoint's chat_template.jinja maps these names to a number; the number is rendered in a system message
# "Thinking effort level: X" placed before the first non-system message (template default: 0.9 = high).
EFFORT = [("Off", 0.0), ("Minimal", 0.1), ("Low", 0.2), ("Medium", 0.7), ("High", 0.9), ("Max", 0.99)]
CAPACITY = 1_048_576  # tokens the engine accepts in one session: the model capacity, reached with the automatic expert alias (results/2026-12-01-spec-full-context-alias)
REPLY_MAX = 8192
RESERVE = 512  # tokens kept free for the reply when checking an attachment against remaining capacity
SLICE = 2048  # append granularity: one progress update per slice while a large message is read
TEMP = 1.0  # the checkpoint's generation_config declares temperature-1 sampling
THINK_MAX = 65536  # safety bound on the thinking of one reply (thinking is not counted toward the reply cap)
THINK_SLICE = 1024  # tokens per engine `gen` while the reply is still thinking
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".svg"}
MAX_FILE_BYTES = 8 * 1024 * 1024


class Tok:
    def __init__(self):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(SNAP / "tokenizer.json"))
        self.tok.encode_special_tokens = True  # special-token spellings inside user text stay plain text
        spec = importlib.util.spec_from_file_location("inkling_encoding", HERE / "inkling_encoding.py")
        self.r = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.r
        spec.loader.exec_module(self.r)
        self.special = {}
        for key, spellings in self.r.SPECIAL_TOKEN_SPELLINGS.items():
            ids = [self.tok.token_to_id(s) for s in spellings]
            f = next((i for i in ids if i is not None), None)
            if f is not None:
                self.special[key] = f
        r = self.r
        self.MODEL, self.USER, self.SYS = self.sp(r.MESSAGE_MODEL), self.sp(r.MESSAGE_USER), self.sp(r.MESSAGE_SYSTEM)
        self.TEXT, self.THINK = self.sp(r.CONTENT_TEXT), self.sp(r.CONTENT_THINKING)
        self.END, self.EOS = self.sp(r.END_MESSAGE), self.sp(r.CONTENT_MODEL_END_SAMPLING)
        m = lambda role, c: {"role": role, "content": c}
        self._m = m
        a = self.render([m("system", SYSTEM), m("user", "x")], 0.0)
        self.base = a[:a.index(self.SYS, 1)]  # system prompt only; no effort block, no user turn
        self.hist = [m("system", SYSTEM), m("user", "x"), m("assistant", "y")]
        self.ph = self.render(self.hist, 0.0)
        assert self.ph[-1] == self.EOS, "assistant history must end with EOS"

    def sp(self, name):
        return self.special[name]

    def encode_text(self, text):  # tokenizer protocol used by the renderer
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_special(self, name):
        return self.special[name]

    def count(self, text):
        return len(self.encode_text(text))

    def render(self, msgs, effort):
        return self.r.render_inkling2_messages(msgs, self, reasoning_effort=effort, continue_final_message=False)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def effort_block(self, e):
        r = self.render([self._m("system", SYSTEM), self._m("user", "x")], e)
        assert r[:len(self.base)] == self.base
        return r[len(self.base):r.index(self.USER)]

    def first_frame(self, text):
        full = self.render([self._m("system", SYSTEM), self._m("user", text)], 0.0)
        assert full[:len(self.base)] == self.base
        return full[full.index(self.USER):]

    def next_frame(self, text):
        full = self.render(self.hist + [self._m("user", text)], 0.0)
        assert full[:len(self.ph)] == self.ph
        return full[len(self.ph):]


def build_delta(tok, first, sent_effort, effort, close_ids, body):
    """Token IDs appended to the session for one user turn: the closing tokens of an interrupted reply, the thinking-effort
    block when the effort changed since the last turn, and the user frame (first turn of a chat or a later one)."""
    delta = list(close_ids)
    if sent_effort != effort:
        delta += tok.effort_block(effort)
    delta += tok.first_frame(body) if first else tok.next_frame(body)
    return delta


def close_ids_after(tok, reason, ids):
    """Tokens that close a reply which did not end with EOS (stopped / max / capacity), so the next turn is well formed."""
    return [] if reason == "eos" else ([] if ids and ids[-1] == tok.END else [tok.END]) + [tok.EOS]


def next_gen(tok, ctx, n_think, n_answer, answering, max_answer=REPLY_MAX, max_think=THINK_MAX, think_slice=THINK_SLICE):
    """Counting rule of a reply: the reply cap limits ANSWER tokens only; thinking is bounded separately by max_think.
    Returns (max_tokens, stop_ids, None) for the next engine `gen`, or (0, None, reason) when the reply is over
    (reason 'max' = answer cap, 'max_thinking' = thinking bound, 'capacity' = context full). While thinking, a gen is a
    slice that also stops at the answer-start token, so the answer cap is applied exactly from its first token."""
    room = CAPACITY - ctx - 1
    if room < 1:
        return 0, None, "capacity"
    if answering:
        if n_answer >= max_answer:
            return 0, None, "max"
        return min(max_answer - n_answer, room), [tok.EOS], None
    if n_think >= max_think:
        return 0, None, "max_thinking"
    return min(think_slice, max_think - n_think, room), [tok.EOS, tok.TEXT], None


def after_gen(tok, reason, last_id):
    """Final reason when the reply is over after one engine `gen`, else None (a slice ended: ask next_gen again)."""
    if reason == "eos":
        return "eos" if last_id == tok.EOS else None  # stopped at the answer-start token: the answer phase begins
    if reason == "max":
        return None
    return reason  # stopped / capacity


def read_attachment(path):
    """Return (name, text, error). Only UTF-8 text without NUL bytes is accepted."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in IMAGE_EXT:
        return p.name, None, "images are not supported (the engine runs the text model only)"
    try:
        size = p.stat().st_size
        if size > MAX_FILE_BYTES:
            return p.name, None, f"too large ({size >> 20} MiB > {MAX_FILE_BYTES >> 20} MiB)"
        raw = p.read_bytes()
    except OSError as e:
        return p.name, None, f"cannot read ({e.strerror})"
    if b"\0" in raw[:65536]:
        return p.name, None, "binary file"
    try:
        return p.name, raw.decode("utf-8"), None
    except UnicodeDecodeError:
        return p.name, None, "not UTF-8 text"


def attachment_block(name, text):
    return f'<attached_file name="{name}">\n{text.rstrip(chr(10))}\n</attached_file>\n\n'


# ---- minimal markdown -> Qt rich text
def md_html(text, c):
    out, parts = [], re.split(r"(```[^\n]*\n.*?(?:```|\Z))", text, flags=re.S)
    for i, part in enumerate(parts):
        if i % 2:
            body = re.sub(r"^```[^\n]*\n", "", part)
            body = re.sub(r"```\Z", "", body).rstrip("\n")
            out.append(f'<table width="100%" cellspacing="0" cellpadding="8"><tr><td bgcolor="{c["code"]}">'
                       f'<pre style="font-family:{c["mono"]};font-size:12px;margin:0">{html.escape(body)}</pre></td></tr></table>')
        else:
            part = part.lstrip("\n") if i else part
            part = part.rstrip("\n") if i < len(parts) - 1 else part
            s = html.escape(part)
            s = re.sub(r"`([^`\n]+)`", lambda m: f'<span style="font-family:{c["mono"]};background-color:{c["code"]}"> {m.group(1)} </span>', s)
            s = re.sub(r"\*\*([^*\n]+)\*\*", r"<b>\1</b>", s)
            s = re.sub(r"^#{1,6} +(.+)$", r"<b>\1</b>", s, flags=re.M)
            out.append(s.replace("\n", "<br>"))
    return "".join(out)


# ---- long-context filler: the existing 950k-token mixed document binder, fed in as well-formed user turns
# "Fill context" appends this UTF-8 text file as a user turn; it is not shipped (any long document works).
BINDER = Path(os.environ.get("CHAT_FILL_DOC") or Path(os.environ.get("WS", HERE.parent)) / "data/fill.txt")
BINDER_INTRO = "I have collected the following documentation for our review. Please use it for my follow-up questions.\n\n"
MORE_INTRO = "Here are further documents from the same collection, to be used together with the earlier ones.\n\n"
CHARS_PER_TOKEN = 3.43  # first guess; the chunk is re-cut after one real tokenization


def binder_body():
    path = Path(os.environ.get("CHAT_FILL_DOC") or BINDER)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Fill document missing at {path}. Place a UTF-8 text file there or set CHAT_FILL_DOC to its path."
        ) from None
    # Our generated dossier repeats BINDER_INTRO in the chat frame. Keep user-provided text intact.
    if text.startswith(BINDER_INTRO):
        body = text[len(BINDER_INTRO):].lstrip("\n")
        if body.startswith("Document: "):
            return body
    return text


def _find(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    raise ValueError("placeholder not found")


def affixes(tok, first):
    """Token IDs before / after the body of one user turn, through the same renderer the chat uses."""
    ph = "@@"
    ids = tok.encode_text(ph)
    frame = tok.first_frame(ph) if first else tok.next_frame(ph)
    i = _find(frame, ids)
    return frame[:i], frame[i + len(ids):]


def prepare_fill(tok, body, off, need, first):
    """Tokenize the next part of the binder: about `need` body tokens starting at char offset `off`.
    Returns (intro_ids, body_ids, new_offset). Cuts at a line boundary; never raises past the end of the text."""
    intro = tok.encode_text(BINDER_INTRO if first else MORE_INTRO)
    need = max(need - len(intro), 0)
    end = min(len(body), off + int(need * CHARS_PER_TOKEN))
    for _ in range(3):
        cut = body.rfind("\n", off, end) if end < len(body) else end
        cut = end if cut <= off else cut
        ids = tok.encode_text(body[off:cut])
        if len(ids) <= need and (len(ids) >= need * 0.995 or cut >= len(body)):
            return intro, ids, cut
        end = off + max(int((cut - off) * need / max(len(ids), 1)), 1)
        end = min(end, len(body))
    ids = ids[:need]
    return intro, ids, cut
