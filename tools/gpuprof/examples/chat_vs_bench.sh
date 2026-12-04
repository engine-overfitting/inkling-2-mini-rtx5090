#!/usr/bin/env bash
# gpuprof first use (gap 1): trace scan_steps (bench) and chat_server (the chat window's process) decoding at the
# same context on the same binary build, then `gpuprof diff` them.
#   bash chat_vs_bench.sh OUTDIR CTX [plain]     (run inside one gpu-run --quiet hold)
# CTX tokens of long-v1 are prefilled; the bench decodes rows=1 graph steps, chat_server generates 256 tokens
# at temperature 0.7 (seed 1) through its line protocol. 'plain' adds untraced runs of both for the overhead.
set -uo pipefail
OUT=${1:?outdir}; CTX=${2:-4096}; PLAIN=${3:-}
source "$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir)/../serving-engine/scripts/env.sh"
BIN=${BIN:-$WS/.build/cargo-target/gpuprof/release/examples}
GP="python3 $(dirname "$0")/../gpuprof.py"
IDS=$WS/.cache/artifacts/long-chat-acceptance/long-v1/initial.u32
ROWS=$WS/.cache/artifacts/fin-smallop/inputs/rows512.u32
mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem --format=csv,noheader -lms 200 > "$OUT/idle_smi.csv" &
P=$!; sleep 3; kill $P; wait $P 2>/dev/null || true
python3 - "$IDS" "$CTX" "${GEN:-256}" > "$OUT/chat_in.txt" <<'EOF'
import sys, struct
ids = open(sys.argv[1], 'rb').read(4 * int(sys.argv[2]))
n = len(ids) // 4
print('append ' + ' '.join(str(x) for x in struct.unpack(f'<{n}I', ids)))
print('gen ' + sys.argv[3] + ' 1 0.7')
print('quit')
EOF
if [ "$CTX" -le 65536 ]; then
  BENCH=("$BIN/scan_steps" --mode prefill --ctx "$CTX" --ids "$IDS" --rows-ids "$ROWS" --rows 1 --arms 2 --exec graph --reps ${REPS:-200})
else   # the 262k reference number came from bench-fwd
  BENCH=("$BIN/../inkling-rt" bench-fwd --kv fp8 --fast all --t-max 2048 --arena-mib 26000 --ids-u32 "$IDS" --ctx "$CTX" --capacity $((CTX + 16384)) --decode ${REPS:-64} --graph)
fi
CHAT=(bash -c "\"$BIN/chat_server\" < \"$OUT/chat_in.txt\"")
if [ -n "$PLAIN" ]; then
  "${BENCH[@]}" > "$OUT/bench_plain.log" 2>&1
  "${CHAT[@]}" > "$OUT/chat_plain.log" 2>&1
fi
$GP run --manifest --out "$OUT/bench" -- "${BENCH[@]}" > "$OUT/bench_analyze.txt" 2>&1
$GP run --out "$OUT/chat" -- "${CHAT[@]}" > "$OUT/chat_analyze.txt" 2>&1
echo done
