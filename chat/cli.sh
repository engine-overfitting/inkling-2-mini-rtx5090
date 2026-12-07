#!/usr/bin/env bash
# Command-line chat, foreground. Same engine, chat template and sampling (T = 1) as the window.
#   bash chat/cli.sh [--drafter none|dspark|dflash2|alternate] [--width N] [--copy L] [--fast-kv] [--no-thinking]   interactive REPL
#   bash chat/cli.sh serve [--drafter D] [--copy L] [--fast-kv]     hold one engine on .cache/chat/cli.sock (run it in the background)
#   bash chat/cli.sh ask [--new] [--effort X] [--max N] [--json] [--log FILE] MESSAGE|-
#   bash chat/cli.sh status [--wait SECS] | stop
# The engine's default drafter is DFlash 2 at width 3. Its weights are third-party and not shipped: when the file is not
# at $CHAT_DFLASH2 (default weights/dflash2/model.safetensors) this script starts the engine with DSpark instead.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../scripts/env.sh"
[ -x "$WS/.venv/bin/python" ] && [ -x "$CHAT_BIN" ] || { echo "run scripts/setup.sh first"; exit 1; }
export CHAT_ENGINE_COMMIT="${CHAT_ENGINE_COMMIT:-$(git -C "$HERE" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}"
mkdir -p "$WS/.cache/chat"
EXTRA=()
case "${1:-}" in ""|-*|serve|repl)
  # fall back only when the caller chose neither a drafter nor a DFlash 2 file (argparse accepts "--x V" and "--x=V")
  if [ ! -f "$CHAT_DFLASH2" ] && [[ " $* " != *" --drafter "* && " $* " != *" --drafter="* \
       && " $* " != *" --dflash2 "* && " $* " != *" --dflash2="* ]]; then
    echo "DFlash 2 weights not found at $CHAT_DFLASH2: using DSpark" >&2; EXTRA=(--drafter dspark)
  fi ;;
esac
exec "$WS/.venv/bin/python" "$HERE/chat_cli.py" "$@" "${EXTRA[@]}"
