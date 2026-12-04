#!/usr/bin/env bash
# gpuprof numerics fingerprints (task gpuprof).
#
#   fingerprint.sh ops BIN OUT.tsv            per-op hashes: `BIN fingerprint` (every probe point of an eager prefill
#                                             in 2048-row chunks, then 8 graph decode steps) - needs a runtime with
#                                             the fingerprint subcommand (t/gpuprof and later). Run under gpu-run --mem 8.
#   fingerprint.sh build COMMIT...            build inkling-rt at each commit (detached worktree in .cache/tmp,
#                                             own target dir, binary kept in $BISECT/bin, everything else deleted)
#   fingerprint.sh hidden OUT.tsv BIN...      final-hidden hashes that every runtime version can produce (`prefill`):
#                                             T=1 rows (decode path) and 2048-row chunks (prefill path). gpu-run --mem 8.
#   fingerprint.sh compare A.tsv B.tsv        first differing operation (.gz accepted)
# Stored references: agent-doc/results/2026-11-30-gpuprof/fingerprints/ops-<commit>.tsv.gz (main 9624f7d).
#
# Fixed inputs: engine-forward/nf/chat.json (200 tokens) and fin-smallop/inputs/long4k.json (4096 tokens), FP8 KV,
# --fast all, layers 0,6,20,23 (4 expert layers; every non-expert op runs in all 48 visits), arena 6000 MiB.
set -euo pipefail
source "$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir)/../serving-engine/scripts/env.sh"
BISECT=${BISECT:-$WS/.cache/artifacts/gpuprof/bisect}
CHAT=$WS/.cache/artifacts/engine-forward/nf/chat.json
LONG=$WS/.cache/artifacts/fin-smallop/inputs/long4k.json
COMMON=(--kv fp8 --fast all --layers 0,6,20,23 --arena-mib 6000 --capacity 8192)
cmd=${1:?ops|build|hidden|compare}; shift
case "$cmd" in
ops)
  BIN=$1; OUT=$2
  "$BIN" fingerprint "${COMMON[@]}" --t-max 256 --ids-json "$LONG" --decode 8 --graph --out "$OUT" ;;
build)
  mkdir -p "$BISECT/bin"
  for c in "$@"; do
    s=$(git -C "$WS" rev-parse --short "$c")
    [ -x "$BISECT/bin/inkling-rt-$s" ] && { echo "have $s"; continue; }
    wt=$WS/.cache/tmp/fp-$s
    git -C "$WS" worktree add --detach "$wt" "$s" > /dev/null 2>&1
    CARGO_TARGET_DIR=$WS/.build/cargo-target/fp-$s cargo build --release --locked --offline \
      --manifest-path "$wt/serving-engine/runtime/Cargo.toml" --bin inkling-rt > "$BISECT/build-$s.log" 2>&1 \
      && cp "$WS/.build/cargo-target/fp-$s/release/inkling-rt" "$BISECT/bin/inkling-rt-$s" && echo "built $s" || echo "FAILED $s"
    rm -rf "$WS/.build/cargo-target/fp-$s"
    git -C "$WS" worktree remove --force "$wt"
  done ;;
hidden)
  OUT=$1; shift
  echo -e "bin\tinput\tt_max\tsha256_final_hidden" > "$OUT"
  for BIN in "$@"; do
    for spec in "$CHAT:1" "$CHAT:200" "$LONG:256"; do
      f=${spec%:*}; t=${spec##*:}; d=$WS/.cache/tmp/fph-$$; rm -rf "$d"
      "$BIN" prefill "${COMMON[@]}" --t-max "$t" --ids-json "$f" --out "$d" > "$d.log" 2>&1 || { echo -e "$(basename "$BIN")\t$(basename "$f")\t$t\tFAILED:$(tail -1 "$d.log" | tr "\t" " ")" >> "$OUT"; continue; }
      h=$(sha256sum "$d"/*.final_hidden.bin | cut -c1-16)
      echo -e "$(basename "$BIN")\t$(basename "$f")\t$t\t$h" >> "$OUT"
      rm -rf "$d" "$d.log"
    done
  done
  cat "$OUT" ;;
compare)
  python3 - "$1" "$2" <<'EOF'
import sys, gzip
op = lambda p: gzip.open(p, 'rt') if p.endswith('.gz') else open(p)
a = [l.rstrip('\n').split('\t') for l in op(sys.argv[1])][1:]
b = [l.rstrip('\n').split('\t') for l in op(sys.argv[2])][1:]
ka = {tuple(x[:3]): x[4] for x in a}; kb = {tuple(x[:3]): x[4] for x in b}
diff = [x for x in a if tuple(x[:3]) in kb and kb[tuple(x[:3])] != x[4]]
print(f"{len(a)} / {len(b)} points, {len(diff)} differ, {len(set(ka) ^ set(kb))} only in one")
for x in diff[:15]:
    print('  first diffs:', '\t'.join(x[:4]))
EOF
  ;;
esac
