#!/usr/bin/env bash
# Start the chat window + resident engine (detached). Usage: bash chat/run.sh [options]
# Engine default: FP8 keys and values for the whole session, FP8 output layer, experts moved to host memory
# automatically when the card fills, 1,048,576-token capacity, speculative decoding with DFlash 2 at width 3.
# Stop: close the window (ends the engine, frees the GPU) or `bash chat/stop.sh`. Log: .cache/chat/gui.log
# Options: --fast-kv               NVFP4 far values under memory pressure (faster near 1M, 1.21-1.24x the noise floor).
#          --target-head bf16      the original BF16 output layer (byte-identical scores to the reference).
#          --drafter dflash2 | dspark | both | alternate | none    default dflash2; both / alternate load both drafters.
#                                  DFlash 2's weights are third-party and not shipped: without the file at $CHAT_DFLASH2
#                                  (default weights/dflash2/model.safetensors) this script starts with DSpark.
#          --dflash2 PATH          where the DFlash 2 weights are.
#          --width N               draft width (1..7) instead of the engine's preset.
#          --copy L                copy proposal: chains of up to L tokens copied from the session log (default 7; 0 = off).
#          --copy-streak S         after a fully accepted copy round that continues the same source, chains of up to S
#                                  tokens (8..15, a 16-row exact verify); default 15; 0 = chains stay at --copy L.
#          --fill 256k | 900k | N  fill the chat with a long document ($CHAT_FILL_DOC, default data/fill.txt) at start.
set -euo pipefail
MODE=(); FILL=""; DRAFTER=""; COPY=(); COPYL=7; STREAK=15
while [ $# -gt 0 ]; do
  case "$1" in
    --fill) FILL="${2:?--fill needs a size, e.g. 256k}"; shift 2 ;;
    --drafter) DRAFTER="${2:?--drafter none|dspark|dflash2|both|alternate}"; shift 2 ;;
    --dflash2) export CHAT_DFLASH2="$(realpath -m -- "${2:?--dflash2 weights path}")"; shift 2 ;;
    --width) MODE+=(--width "${2:?--width 1..7}"); shift 2 ;;
    --target-head) MODE+=(--target-head "${2:?--target-head bf16|fp8}"); shift 2 ;;
    --fast-kv) MODE+=(--fast-kv); shift ;;
    --copy) COPY=(--copy "${2:?--copy L (0..7)}"); COPYL="$2"; shift 2 ;;
    --copy-streak) STREAK="${2:?--copy-streak S (0, or 8..15)}"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../scripts/env.sh"
[ -x "$WS/.venv/bin/python" ] && [ -x "$CHAT_BIN" ] || { echo "run scripts/setup.sh first"; exit 1; }
if [ -z "$DRAFTER" ] && [ ! -f "$CHAT_DFLASH2" ]; then
  echo "DFlash 2 weights not found at $CHAT_DFLASH2: using DSpark"; DRAFTER=dspark
fi
if [[ "$DRAFTER" == both || "$DRAFTER" == alternate ]]; then DRAFTER=both; export CHAT_DRAFTER_MODE=alternate; fi
if [[ -n "$DRAFTER" ]]; then MODE+=(--drafter "$DRAFTER"); fi
if [ "$DRAFTER" != none ] && [ "$COPYL" != 0 ]; then COPY+=(--copy-streak "$STREAK"); fi
export CHAT_FILL="$FILL"
export CHAT_ENGINE_COMMIT="${CHAT_ENGINE_COMMIT:-$(git -C "$HERE" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}"
mkdir -p "$WS/.cache/chat"
cd "$HERE"
setsid nohup "$WS/.venv/bin/python" "$HERE/chat_gui.py" \
  gpu-run --who chat --why "interactive chat window" --mem 30 --wait 600 -- "$CHAT_BIN" "${COPY[@]+"${COPY[@]}"}" "${MODE[@]}" \
  > "$WS/.cache/chat/gui.log" 2>&1 < /dev/null &
echo "chat window starting (drafter ${DRAFTER:-dflash2}), pid $!; log: $WS/.cache/chat/gui.log"
