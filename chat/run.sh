#!/usr/bin/env bash
# Start the chat window + resident engine (detached). Usage: bash chat/run.sh [--fill N] [--drafter D] [--copy L]
# Stop: close the window (ends the engine, frees the GPU) or `bash chat/stop.sh`. Log: .cache/chat/gui.log
# Options: --fill 256k | 900k | N   fill the chat with a long document ($CHAT_FILL_DOC, default data/fill.txt) at start.
#          --drafter both | dspark | dflash2 | none   speculative drafters kept resident. Default: both, with the
#          window on Alternate, when the DFlash 2 weights file exists ($CHAT_DFLASH2); otherwise dspark.
#          --copy L          copy proposal: chains of up to L tokens copied from the session log (default 7; 0 = off).
#          --copy-streak S   after a fully accepted copy round that continues the same source, propose chains of up
#                            to S tokens (8..15, a 16-row exact verify); default 15; 0 = chains stay at --copy L.
set -euo pipefail
FILL=""; DRAFTER=""; COPY=""; COPYL=7; STREAK=15
while [ $# -gt 0 ]; do
  case "$1" in
    --fill) FILL="${2:?--fill needs a size, e.g. 256k}"; shift 2 ;;
    --drafter) DRAFTER="${2:?--drafter none|dspark|dflash2|both}"; shift 2 ;;
    --copy) COPY="--copy ${2:?--copy L (0..7)}"; COPYL="$2"; shift 2 ;;
    --copy-streak) STREAK="${2:?--copy-streak S (0, or 8..15)}"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../scripts/env.sh"
[ -x "$WS/.venv/bin/python" ] && [ -x "$CHAT_BIN" ] || { echo "run scripts/setup.sh first"; exit 1; }
if [ -z "$DRAFTER" ]; then
  if [ -f "$CHAT_DFLASH2" ]; then DRAFTER=both; export CHAT_DRAFTER_MODE="${CHAT_DRAFTER_MODE:-alternate}"; else DRAFTER=dspark; fi
fi
X=""; case "$DRAFTER" in dflash2|both) X="--dflash2 $CHAT_DFLASH2";; esac
if [ "$DRAFTER" != none ] && [ "$COPYL" != 0 ] && [ "$STREAK" != 0 ]; then COPY="$COPY --copy-streak $STREAK"; fi
export CHAT_FILL="$FILL"
export CHAT_ENGINE_COMMIT="${CHAT_ENGINE_COMMIT:-$(git -C "$HERE" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}"
mkdir -p "$WS/.cache/chat"
cd "$HERE"
setsid nohup "$WS/.venv/bin/python" "$HERE/chat_gui.py" \
  gpu-run --who chat --why "interactive chat window" --mem 30 --wait 600 -- "$CHAT_BIN" --drafter "$DRAFTER" $X $COPY \
  > "$WS/.cache/chat/gui.log" 2>&1 < /dev/null &
echo "chat window starting (drafter $DRAFTER), pid $!; log: $WS/.cache/chat/gui.log"
