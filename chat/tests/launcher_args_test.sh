#!/usr/bin/env bash
# CPU-only test of the launcher argument logic (cli.sh, run.sh, setup.sh directory creation). Starts no engine.
# It copies the scripts into a scratch tree whose .venv/bin/python is a stub that prints its arguments.
set -uo pipefail
SRC="$(cd "$(dirname "$0")/../.." && pwd)"
TMPROOT="${TMPDIR:-$SRC/.cache/tmp}"; mkdir -p "$TMPROOT"
T="$(mktemp -d "$TMPROOT/launcher-test.XXXXXX")"; trap 'rm -rf "$T"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

mkdir -p "$T/ws/chat" "$T/ws/scripts" "$T/ws/.venv/bin"
cp "$SRC/chat/cli.sh" "$SRC/chat/run.sh" "$T/ws/chat/"; cp "$SRC/scripts/env.sh" "$T/ws/scripts/"
printf '#!/usr/bin/env bash\nprintf "ARGS:"; for a in "$@"; do printf " [%%s]" "$a"; done; echo\necho "DFLASH2=$CHAT_DFLASH2"\n' > "$T/ws/.venv/bin/python"
chmod +x "$T/ws/.venv/bin/python"
export CHAT_BIN=/bin/true INKLING_SNAPSHOT="$T/snap" CARGO_TARGET_DIR="$T/target"
unset CHAT_DFLASH2   # default points at $WS/weights/dflash2/model.safetensors, which does not exist in the scratch tree

cli() { (cd "$T" && bash "$T/ws/chat/cli.sh" "$@" 2>&1); }
o="$(cli)";                                       check "cli: no flags, missing weights -> dspark fallback" '[[ "$o" == *"[--drafter] [dspark]"* ]]'
o="$(cli --dflash2 /x/y.safetensors)";            check "cli: --dflash2 PATH -> no fallback"   '[[ "$o" != *dspark* && "$o" == *"[--dflash2] [/x/y.safetensors]"* ]]'
o="$(cli --dflash2=/x/y.safetensors)";            check "cli: --dflash2=PATH -> no fallback"   '[[ "$o" != *dspark* ]]'
o="$(cli --drafter none)";                        check "cli: --drafter none -> no fallback"   '[[ "$o" != *dspark* ]]'
o="$(cli --drafter=none)";                        check "cli: --drafter=none -> no fallback"   '[[ "$o" != *dspark* ]]'
o="$(cli --width 3)";                             check "cli: unrelated flag still falls back" '[[ "$o" == *"[--drafter] [dspark]"* ]]'
o="$(cli ask hi)";                                check "cli: ask subcommand untouched"        '[[ "$o" != *dspark* ]]'

# run.sh: background launch; the stub prints into $T/ws/.cache/chat/gui.log
run() { (cd "$T/sub" && bash "$T/ws/chat/run.sh" "$@" >/dev/null 2>&1); sleep 0.5; cat "$T/ws/.cache/chat/gui.log"; }
mkdir -p "$T/sub"
o="$(run --dflash2 ./a/b.safetensors)"
check "run: relative --dflash2 -> absolute, based on caller cwd" '[[ "$o" == *"DFLASH2=$T/sub/a/b.safetensors"* ]]'
o="$(run --dflash2 /abs/m.safetensors)";           check "run: absolute --dflash2 unchanged" '[[ "$o" == *"DFLASH2=/abs/m.safetensors"* ]]'
o="$(run --dflash2 "$T/sub/sp ace/m.safetensors" --copy 3)"
check "run: path with a space survives; --copy 3 + streak as separate words" '[[ "$o" == *"DFLASH2=$T/sub/sp ace/m.safetensors"* && "$o" == *"[--copy] [3] [--copy-streak] [15]"* ]]'
o="$(run --dflash2 /abs/m.safetensors --copy 0)";  check "run: --copy 0 -> [--copy] [0], no streak" '[[ "$o" == *"[--copy] [0]"* && "$o" != *streak* ]]'
o="$(run --dflash2 /abs/m.safetensors --drafter none)"; check "run: --drafter none -> no copy words" '[[ "$o" != *"--copy"* ]]'
o="$(run --dflash2 /abs/m.safetensors)";           check "run: default -> streak only (COPY empty)" '[[ "$o" == *"[--copy-streak] [15]"* ]]'

# setup.sh: tee into a directory that does not exist fails; the added mkdir -p fixes it
bad="$(bash -c 'set -euo pipefail; echo sha256=00 | tee "$1/missing/fold.log"' _ "$T/x" 2>&1)"; rc=$?
check "setup: tee into a missing dir fails without mkdir (premise)" '[ $rc -ne 0 ]'
check "setup.sh contains mkdir -p before the fold step" 'awk "/mkdir -p .*dspark-readout/{m=NR} /fold_readout.py/{f=NR} END{exit !(m && f && m<f)}" "$SRC/scripts/setup.sh"'
# run the fold block of setup.sh (extracted) with stubs
mkdir -p "$T/s/tools" "$T/s/.venv/bin"
awk '/^if \[ ! -f "\$DSPARK_READOUT_FOLDED" \]; then/,/^fi$/' "$SRC/scripts/setup.sh" > "$T/block.sh"
fold() {  # $1 = what the stub fold prints
  rm -rf "$T/s/.cache"
  printf '#!/usr/bin/env bash\nif [ "$1" = -m ]; then exit 0; fi\n%s\n' "$1" > "$T/s/.venv/bin/python"; chmod +x "$T/s/.venv/bin/python"
  (set -euo pipefail; WS="$T/s"; INKLING_SNAPSHOT=x; DSPARK_READOUT_FOLDED="$WS/.cache/dspark-readout/folded.safetensors"; source "$T/block.sh") >/dev/null 2>&1
}
fold 'echo sha256=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'; rc=$?
check "setup: fresh tree, fold prints sha -> success, .sha256 non-empty" '[ $rc -eq 0 ] && [ -s "$T/s/.cache/dspark-readout/folded.safetensors.sha256" ]'
fold 'echo no hash here'; rc=$?
check "setup: fold prints no sha -> fails and removes empty .sha256" '[ $rc -ne 0 ] && [ ! -e "$T/s/.cache/dspark-readout/folded.safetensors.sha256" ]'
for f in cli.sh run.sh; do bash -n "$SRC/chat/$f" || fail=1; done; bash -n "$SRC/scripts/setup.sh" || fail=1
[ $fail -eq 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
