#!/usr/bin/env bash
# Streaming-read rate vs kernel size (synthetic graph, PDL on, 12 tiny kernels between reads) and the ncu DRAM-bytes
# check with the GB202 metric names.   bash ramp.sh OUTDIR   (gpu-run --mem 3; timing arms want --quiet)
set -uo pipefail
OUT=${1:?outdir}
source "$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir)/../serving-engine/scripts/env.sh"
B=$WS/.build/gpuprof
GP="python3 $(dirname "$0")/../gpuprof.py"
mkdir -p "$OUT"
for mb in 2 8 32 128 512; do
  layers=$(( 1536 / mb )); [ $layers -gt 48 ] && layers=48; [ $layers -lt 2 ] && layers=2
  $GP run --out "$OUT/mb$mb" -- "$B/synth" --steps 50 --mb $mb --layers $layers --tiny 12 > "$OUT/mb$mb.txt" 2>&1
done
$GP counters --out "$OUT/ncu" --launch-count 39 -- "$B/synth" --steps 1 --layers 3 --tiny 12 > "$OUT/ncu.txt" 2>&1
echo done
