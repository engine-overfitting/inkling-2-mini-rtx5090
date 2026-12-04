#!/usr/bin/env bash
# Print the engine executable the chat front ends start ($CHAT_BIN, set by scripts/env.sh; built by scripts/setup.sh).
set -euo pipefail
source "$(dirname "$0")/../scripts/env.sh"
[[ -f "$CHAT_BIN" && -x "$CHAT_BIN" ]] || { echo "engine binary missing: $CHAT_BIN (run scripts/setup.sh)" >&2; exit 1; }
realpath -- "$CHAT_BIN"
