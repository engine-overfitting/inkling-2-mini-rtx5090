#!/usr/bin/env bash
# One-time setup: build the engine, create the Python environment of the chat front ends, derive DSpark's folded readout.
# Needs: an RTX 5090 (sm_120a), CUDA 13.0 toolkit (nvcc; CUDA_HOME), rustc 1.95 (rustup reads runtime/rust-toolchain.toml),
# Python >= 3.11, and the Inkling 2 Mini checkpoint on disk (INKLING_SNAPSHOT, default: the Hugging Face cache).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -f "$INKLING_SNAPSHOT/model-00001-of-00001.safetensors" ] || { echo "set INKLING_SNAPSHOT to the Inkling-2-Mini checkpoint directory"; exit 1; }
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "nvcc not found: set CUDA_HOME (CUDA 13.0)"; exit 1; }

echo "== engine (no third-party crates; the build needs no network)"
( cd "$WS/runtime" && cargo build --release --locked --offline --features dspark --example chat_server \
  && cargo build --release --locked --offline --features dspark,far-repair --example dspark_loop --example verify_rows )   # benchmarks

echo "== Python environment ($WS/.venv)"
[ -x "$WS/.venv/bin/python" ] || python3 -m venv "$WS/.venv"
"$WS/.venv/bin/python" -m pip install --quiet --upgrade pip
"$WS/.venv/bin/python" -m pip install --quiet -r "$WS/chat/requirements.txt"

if [ ! -f "$DSPARK_READOUT_FOLDED" ]; then
  echo "== DSpark folded readout (CPU, a few minutes; needs torch for one matmul)"
  "$WS/.venv/bin/python" -m pip install --quiet -r "$WS/tools/requirements.txt"
  mkdir -p "$WS/.cache/dspark-readout" "$(dirname "$DSPARK_READOUT_FOLDED")"
  "$WS/.venv/bin/python" "$WS/tools/fold_readout.py" --snapshot "$INKLING_SNAPSHOT" --out "$DSPARK_READOUT_FOLDED" --threads 8 | tee "$WS/.cache/dspark-readout/fold.log"
  sed -n 's/.*sha256=\([0-9a-f]\{64\}\).*/\1/p' "$WS/.cache/dspark-readout/fold.log" > "$DSPARK_READOUT_FOLDED.sha256"
  if [ ! -s "$DSPARK_READOUT_FOLDED.sha256" ]; then
    rm -f "$DSPARK_READOUT_FOLDED.sha256"
    echo "fold_readout.py printed no sha256=<64 hex> line (see $WS/.cache/dspark-readout/fold.log); folded readout is not usable" >&2
    exit 1
  fi
fi
echo "ready: bash chat/cli.sh    or    bash chat/run.sh"
