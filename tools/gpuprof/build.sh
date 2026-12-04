#!/usr/bin/env bash
# Build the gpuprof tracer (LD_PRELOAD library) and the synthetic graph program into $WS/.build/gpuprof.
# Uses the host CUDA 13.0 toolkit read-only (CUPTI lives in targets/x86_64-linux, not extras/CUPTI).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CUDA=${CUDA_HOME:-/usr/local/cuda-13.0}
INC=$CUDA/targets/x86_64-linux/include
LIB=$CUDA/targets/x86_64-linux/lib
OUT=${GPUPROF_BUILD:-$WS/.build/gpuprof}
mkdir -p "$OUT"
g++ -O2 -fPIC -std=c++17 -c -o "$OUT/pm.o" "$HERE/src/pm.cpp" -I"$INC"
gcc -O2 -fPIC -Wall -c -o "$OUT/libgpuprof.o" "$HERE/src/libgpuprof.c" -I"$INC"
g++ -shared -o "$OUT/libgpuprof.so.new" "$OUT/libgpuprof.o" "$OUT/pm.o" -L"$LIB" -lcupti -lnvperf_host -lnvperf_target -Wl,-rpath,"$LIB" -lcuda -lpthread -ldl && mv "$OUT/libgpuprof.so.new" "$OUT/libgpuprof.so"   # atomic: running processes keep the old inode
$CUDA/bin/nvcc -O2 -arch=sm_120 -std=c++17 -o "$OUT/synth" "$HERE/src/synth.cu"
echo "built: $OUT/libgpuprof.so $OUT/synth"
g++ -O2 -std=c++17 -o "$OUT/pm_list" "$HERE/src/pm_list.cpp" -I"$INC" -L"$LIB" -lcupti -lnvperf_host -lnvperf_target -Wl,-rpath,"$LIB" -lcuda
echo "built: $OUT/pm_list"
g++ -O2 -std=c++17 -DPM_MAIN -o "$OUT/gpuprof_pm" "$HERE/src/pm.cpp" -I"$INC" -L"$LIB" -lcupti -Wl,-rpath,"$LIB" -lcuda -lpthread
echo "built: $OUT/gpuprof_pm"
