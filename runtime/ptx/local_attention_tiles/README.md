# Native tile64 local attention

Cargo assembles these PTX sources with the configured CUDA toolkit's ptxas and
embeds both cubins in the runtime. The default fast path covers one query row
at position 1,023 or later, with FP8 K/V in a 1,088-row local ring and one
separate staged row. Set `INKLING_LOCAL_ATTENTION=legacy` for comparisons with
the previous implementation.

The split grid is 8 KV heads by 16 tiles of 64 keys. It uses 128 threads and
36,864 bytes of dynamic shared memory. The merge launches one block of 128
threads for each of the 24 query heads and consumes the existing FP32 partials
buffer. The two trailing device-pointer arguments on each entry are Triton's
global and profiling scratch. Both sizes are zero.

To regenerate the PTX, run the CPU exporter from the repository root using the
project's engine environment with Triton 3.8.0. Choose a fresh export directory.
The normalizer removes debug-only file and line information and sets the PTX ISA
version to 9.0, supported by the CUDA 13.0 build toolchain.

```bash
source serving-engine/scripts/env.sh
export CUDA_VISIBLE_DEVICES=''
export_dir="$WS/.build/local-attention-regen"
"$WS/.venvs/engine/bin/python" serving-engine/experiments/local_attention_tiles/aot.py \
  --blocks 64 --output "$export_dir"
python serving-engine/runtime/ptx/local_attention_tiles/normalize.py "$export_dir/block64"
```

The native build uses `--gpu-name=sm_120a --fmad=false --regAllocOptLevel=2`.
Compiler revisions may produce different machine instructions. A rebuilt
variant is evaluated with its own operator, whole-step, and quality controls.
