#!/usr/bin/env bash
# gpuprof self-check on the synthetic graph (no model, ~1.6 GiB): tracer + overhead, counter availability,
# ncu per-node DRAM bytes against the known 32 MiB per read node.   bash synth_check.sh OUTDIR
set -uo pipefail
OUT=${1:?outdir}
source "$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir)/../serving-engine/scripts/env.sh"
B=$WS/.build/gpuprof
GP="python3 $(dirname "$0")/../gpuprof.py"
mkdir -p "$OUT"
$GP run --overhead --out "$OUT/trace" -- "$B/synth" --steps 200 --manifest "$OUT/trace/manifest.tsv" > "$OUT/trace.txt" 2>&1
$GP run --overhead --out "$OUT/trace_eager" -- "$B/synth" --steps 50 --graph 0 > "$OUT/trace_eager.txt" 2>&1
"$B/pm_list" > "$OUT/pm_list.txt" 2>&1
# one graph step = 3 x (1 read + 12 tiny) = 39 kernel nodes; skip nothing (the first graph launch is step 0)
$GP counters --out "$OUT/ncu" --launch-count 39 -- "$B/synth" --steps 1 --layers 3 --tiny 12 > "$OUT/ncu.txt" 2>&1
$GP counters --out "$OUT/ncu_nc" --cache none --launch-count 39 -- "$B/synth" --steps 1 --layers 3 --tiny 12 > "$OUT/ncu_nc.txt" 2>&1
echo done
