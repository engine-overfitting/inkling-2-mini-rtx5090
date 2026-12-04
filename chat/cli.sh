#!/usr/bin/env bash
# Command-line chat, foreground. Same engine, chat template and sampling (T = 1) as the window.
#   bash chat/cli.sh [--drafter none|dspark|dflash2|alternate] [--copy L] [--no-thinking]   interactive REPL
#   bash chat/cli.sh serve [--drafter D] [--copy L]     hold one engine on .cache/chat/cli.sock (run it in the background)
#   bash chat/cli.sh ask [--new] [--effort X] [--max N] [--json] [--log FILE] MESSAGE|-
#   bash chat/cli.sh status [--wait SECS] | stop
# Default drafter: DFlash 2 when its weights file exists ($CHAT_DFLASH2), else DSpark.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../scripts/env.sh"
[ -x "$WS/.venv/bin/python" ] && [ -x "$CHAT_BIN" ] || { echo "run scripts/setup.sh first"; exit 1; }
export CHAT_ENGINE_COMMIT="${CHAT_ENGINE_COMMIT:-$(git -C "$HERE" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}"
mkdir -p "$WS/.cache/chat"
exec "$WS/.venv/bin/python" "$HERE/chat_cli.py" "$@"
