# Chat front ends

A PySide6 window (`run.sh`) and a terminal chat (`cli.sh`) over the resident-session engine
`runtime/examples/chat_server.rs`. The session starts empty and grows turn by turn; each turn computes only its new
suffix. Sampling is T = 1, as the checkpoint's generation config declares. Run `scripts/setup.sh` once first.

- `bash chat/cli.sh` — interactive. `cli.sh serve` holds one engine in the background, `cli.sh ask "..."` sends one
  message to it (`--json` for machine-readable output), `cli.sh status`, `cli.sh stop`.
- `bash chat/run.sh [--drafter dflash2|dspark|alternate|none] [--width N] [--fast-kv] [--target-head bf16] [--copy L]
  [--copy-streak S] [--fill 256k|900k|N]` — the window. Close it or run `chat/stop.sh` to end the engine and free the GPU. Log: `.cache/chat/gui.log`.
- The window and the CLI exclude each other: each declares 30 GiB to `gpu-run`.

**Window.** Enter sends, Shift+Enter is a newline; Send turns into Stop while a reply streams. "Thinking effort" is
the chat template's own mechanism (a system message `Thinking effort level: X`). Text files can be dropped on the
window and go into the message as `<attached_file>` blocks. Live meters show decode tok/s, prefill tok/s and context
tokens / capacity, all from engine events. "Fill context" appends a long document of your own (`CHAT_FILL_DOC`,
default `data/fill.txt`) as a user turn, to feel the speed at long context.

**Engine defaults.** FP8 keys and values for the whole session, losslessly packed past 700,000 rows when experts
would otherwise have to leave the card (same tokens out; `INKLING_JOINT_FP8=0` turns it off); an FP8 output layer
shared by the model and the drafter; cold experts read from pinned host memory when the card fills; DFlash 2 with a
draft width of 3 below 700,000 rows and 5 at or above. `--target-head bf16` keeps the original output weights.
`--fast-kv` uses lossy NVFP4 far values instead of the packed format (1.21 – 1.24x the noise floor).

**Speculative decoding.** A reply runs rounds: the drafter proposes up to *w* tokens (3, or 5 at long context), one multi-row
step of the model verifies them exactly (residual sampling on the device), the accepted tokens plus one bonus or
correction token are committed. The drafter only proposes; the output distribution is the model's.
- *DFlash 2* is the default drafter: it has the best mean tok/s over the measured texts and contexts. It is a
  third-party model whose weights are expected at `$CHAT_DFLASH2`; without that file the scripts start with *DSpark*,
  the checkpoint's own draft head. `--drafter alternate` loads both and draws one at random per reply, so the two can
  be compared on your own conversations without bias. Changing the loaded drafter needs a restart.
- *Copy proposal* (on by default): when the last ≥ 8 tokens of the session occurred earlier in the session, the engine
  proposes what followed (7 tokens, then 15 after a fully accepted round that continues the same source) instead of
  running the drafter, and verifies it the same way. It pays on quoting, extracting and editing; `--copy 0` turns it off.
- As the session grows the engine keeps the drafter and reads the coldest experts from host memory; the status line
  says so once. "New chat" gives them back.

**Acceptance tracker.** The engine reports every verify round; the "Accept" panel shows tokens per round, tok/s and
acceptance by draft depth per drafter, split by context and by thinking / answer. Each reply appends one JSON line to
`.cache/chat/accept-log.jsonl`: counts and timings only, no text and no token ids.
`python chat/accept_report.py [--alternate-only]` prints the same tables.

`inkling_encoding.py` is a copy of the vLLM project's Inkling chat renderer (Apache-2.0, see its header).
`tests/` holds a stub engine and protocol-level checks that need no GPU.
