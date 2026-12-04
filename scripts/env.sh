# source scripts/env.sh        (from anywhere; every script in this repository sources it)
# Sets the paths the engine and the chat front ends read. Override any of them before sourcing.
_ws="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WS="$_ws"                                        # repository root: caches, weights and build output live under it
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WS/target}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"   # nvcc for the device code (sm_120a)

# Inkling 2 Mini checkpoint: the directory that holds model-00001-of-00001.safetensors, mtp.safetensors,
# tokenizer.json and chat_template.jinja. Default: the Hugging Face cache.
if [ -z "${INKLING_SNAPSHOT:-}" ]; then
  _hub="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
  INKLING_SNAPSHOT="$(ls -d "$_hub"/models--thinkingmachines--Inkling-2-Mini/snapshots/*/ 2>/dev/null | head -1)"
fi
export INKLING_SNAPSHOT

# DSpark's folded readout (derived once from the checkpoint by tools/fold_readout.py; scripts/setup.sh builds it)
export DSPARK_READOUT_FOLDED="${DSPARK_READOUT_FOLDED:-$WS/.cache/dspark-readout/folded.safetensors}"
if [ -z "${DSPARK_READOUT_FOLD_SHA256:-}" ] && [ -f "$DSPARK_READOUT_FOLDED.sha256" ]; then
  DSPARK_READOUT_FOLD_SHA256="$(cat "$DSPARK_READOUT_FOLDED.sha256")"
fi
export DSPARK_READOUT_FOLD_SHA256="${DSPARK_READOUT_FOLD_SHA256:-}"
# Optional third-party drafter (DFlash 2). Not downloaded by anything here: put the file there yourself.
export CHAT_DFLASH2="${CHAT_DFLASH2:-$WS/weights/dflash2/model.safetensors}"
export CHAT_BIN="${CHAT_BIN:-$CARGO_TARGET_DIR/release/examples/chat_server}"

export PATH="$WS/scripts:$PATH"                         # gpu-run
unset _ws _hub
