#!/usr/bin/env bash
# gap 2 falsification: does a light foreign GPU client (desktop-like, 2-7 % util) slow graph decode, and does gpuprof
# tag the disturbed steps?  bash interference.sh OUTDIR   (one gpu-run --quiet hold; ~3 min)
# Arms (4k scan_steps, rows=1 graph, 600 steps each): alone | + foreign 60 Hz x 0.5 ms (3 %) | + 60 Hz x 1 ms (6 %)
# | + 144 Hz x 0.3 ms (4 %, wide: 170 CTAs). Each arm traced; then the 3 % arm once more untraced (plain timing).
set -uo pipefail
OUT=${1:?outdir}
source "$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir)/../serving-engine/scripts/env.sh"
BIN=${BIN:-$WS/.build/cargo-target/gpuprof/release/examples}
GP="python3 $(dirname "$0")/../gpuprof.py"
F=$WS/.build/gpuprof/synth
BENCH=("$BIN/scan_steps" --mode prefill --ctx 4096 --ids "$WS/.cache/artifacts/long-chat-acceptance/long-v1/initial.u32"
       --rows-ids "$WS/.cache/artifacts/fin-smallop/inputs/rows512.u32" --rows 1 --arms 2 --exec graph --reps 600)
mkdir -p "$OUT"
arm() {  # name period_ms busy_us ctas
  local name=$1
  if [ "$2" != 0 ]; then "$F" --period-ms "$2" --busy-us "$3" --ctas "$4" --seconds 40 > "$OUT/$name.foreign.log" 2>&1 & FP=$!; sleep 1; fi
  $GP run --out "$OUT/$name" -- "${BENCH[@]}" > "$OUT/$name.txt" 2>&1
  [ "$2" != 0 ] && { kill $FP 2>/dev/null; wait $FP 2>/dev/null; }
}
arm alone 0 0 0
arm f60x500 16.667 500 8
arm f60x1000 16.667 1000 8
arm f144x300w 6.944 300 170
"$F" --period-ms 16.667 --busy-us 500 --ctas 8 --seconds 40 > "$OUT/plain3.foreign.log" 2>&1 & FP=$!; sleep 1
"${BENCH[@]}" > "$OUT/plain_f60x500.log" 2>&1; kill $FP 2>/dev/null; wait $FP 2>/dev/null
"${BENCH[@]}" > "$OUT/plain_alone.log" 2>&1
echo done
