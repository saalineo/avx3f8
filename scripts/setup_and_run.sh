#!/usr/bin/env bash
# avx3f8: idempotent end-to-end setup, build and run.
#
#   ./scripts/setup_and_run.sh              fetch/verify everything, build, boot the chat REPL in QEMU
#   ./scripts/setup_and_run.sh --test       same, then boot headless and check golden token ids + a scripted chat
#   ./scripts/setup_and_run.sh --build-only stop after the ISO is built
#
# Environment: TIER=B (Qwen3-0.6B, default) | A (stories15M toy model); SMP=n QEMU vCPUs (default: min(6, host CPUs)
# with KVM, 1 without); FORCE_TCG=1 to skip KVM; MEM=<MiB> to override the guest RAM; SKIP_CHAT=1 to skip the chat part of --test.
# Re-running only does the steps whose outputs are missing or stale.
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- pins (everything fetched is pinned and checksummed; see scripts/checksums.sha256) -------------------------------
LIMINE_URL=https://github.com/limine-bootloader/limine.git
LIMINE_BIN_COMMIT=aad3edd370955449717a334f0289dee10e2c5f01   # branch v8.x-binary (prebuilt bootloader + limine.h)
LIMINE_DOC_COMMIT=5ed5674868183107ea4f0a42b34799af6fe8efee   # branch v8.x (CONFIG.md / PROTOCOL.md live only there)
HF_QWEN_REV=c1899de289a04d12100db370d81485cdf75e47ca         # Qwen/Qwen3-0.6B
HF_TINY_REV=0bd21da7698eaf29a0d7de3992de8a46ef624add         # karpathy/tinyllamas
LLAMA2C_REV=350e04fe35433e6d2941dce5a1f53308f87058eb         # karpathy/llama2.c (tokenizer.bin)

MODE=run
for a in "$@"; do
  case $a in
    --test) MODE=test ;;
    --build-only) MODE=build ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $a (try --help)" >&2; exit 2 ;;
  esac
done
TIER=${TIER:-B}
case $TIER in B) MODEL=qwen3 ;; A) MODEL=stories15M ;; *) echo "TIER must be A or B" >&2; exit 2 ;; esac

if [ -t 2 ]; then RED=$'\e[1;31m'; BLD=$'\e[1m'; OFF=$'\e[0m'; else RED=; BLD=; OFF=; fi
step() { echo "${BLD}==> $*${OFF}" >&2; }
die() { echo "${RED}error: $*${OFF}" >&2; exit 1; }
quiet() {   # run a noisy build step; show its log only if it fails
  mkdir -p build
  "$@" >build/step.log 2>&1 || { cat build/step.log >&2; die "failed: $*"; }
}

# ---- 1. host tools -------------------------------------------------------------------------------------------------
step "checking host tools"
missing=()
for t in gcc ld make xorriso qemu-system-x86_64 git curl python3 objdump nm sha256sum timeout; do
  command -v "$t" >/dev/null 2>&1 || missing+=("$t")
done
python3 -c 'import venv, ensurepip' >/dev/null 2>&1 || missing+=("python3-venv")
if [ ${#missing[@]} -gt 0 ]; then
  echo "${RED}missing: ${missing[*]}${OFF}" >&2
  cat >&2 <<'EOF'
install them with:
  Debian/Ubuntu:  sudo apt install build-essential binutils coreutils xorriso qemu-system-x86 git curl python3 python3-venv
  macOS (brew):   brew install xorriso qemu git curl python coreutils x86_64-elf-gcc x86_64-elf-binutils
                  (the kernel is built for x86-64 ELF; on macOS run `make CC=x86_64-elf-gcc LD=x86_64-elf-ld` yourself --
                   this script and the Makefile are only tested on Linux)
EOF
  exit 1
fi
[ "$(uname -m)" = x86_64 ] || echo "warning: host is $(uname -m); QEMU will use TCG for the x86-64 guest (very slow)" >&2

# ---- sha256 helpers: verify against scripts/checksums.sha256, record on first sight ----------------------------------
SUMS=scripts/checksums.sha256
verify_or_record() {   # path
  local f=$1 want got
  got=$(sha256sum "$f" | cut -d' ' -f1)
  want=$(awk -v p="$f" '$2 == p { print $1 }' "$SUMS")
  if [ -z "$want" ]; then
    echo "$got  $f" >> "$SUMS"; echo "    recorded sha256 of $f in $SUMS (first download)" >&2
  elif [ "$got" != "$want" ]; then
    rm -f "$f"; die "sha256 mismatch for $f (expected $want, got $got); file removed. If upstream legitimately changed, update $SUMS"
  fi
}
fetch() {   # url dest
  local url=$1 dest=$2
  if [ -s "$dest" ]; then verify_or_record "$dest"; return; fi
  step "downloading $dest"
  mkdir -p "$(dirname "$dest")"
  local prog=-sS; [ -t 2 ] && prog=--progress-bar   # quiet in logs, a bar on a terminal
  curl -fL $prog --retry 3 --retry-delay 2 -C - -o "$dest.part" "$url" || die "download failed: $url"
  mv "$dest.part" "$dest"
  verify_or_record "$dest"
}

# ---- 2. Limine: pinned commit, CLI built, limine.h copied into src/ -------------------------------------------------
step "limine @ ${LIMINE_BIN_COMMIT:0:10}"
if [ "$(git -C vendor/limine rev-parse HEAD 2>/dev/null || true)" != "$LIMINE_BIN_COMMIT" ]; then
  rm -rf vendor/limine; mkdir -p vendor/limine
  git -C vendor/limine init -q
  git -C vendor/limine remote add origin "$LIMINE_URL"
  git -C vendor/limine fetch -q --depth=1 origin "$LIMINE_BIN_COMMIT" || die "cannot fetch Limine $LIMINE_BIN_COMMIT"
  git -C vendor/limine checkout -q FETCH_HEAD
fi
[ "$(git -C vendor/limine rev-parse HEAD)" = "$LIMINE_BIN_COMMIT" ] || die "vendor/limine is not at the pinned commit"
echo "$LIMINE_BIN_COMMIT  limine v8.x-binary (docs: $LIMINE_DOC_COMMIT)" > vendor/limine.commit
quiet make -s -C vendor/limine limine
cmp -s vendor/limine/limine.h src/limine.h || { echo "    updating src/limine.h from the pinned Limine" >&2; cp vendor/limine/limine.h src/limine.h; }
for d in CONFIG.md PROTOCOL.md; do   # the binary branch ships no docs; they are only for reading, but are pinned too
  fetch "https://raw.githubusercontent.com/limine-bootloader/limine/$LIMINE_DOC_COMMIT/$d" "vendor/limine/$d"
done

# ---- 3. exporter venv + model downloads + export ---------------------------------------------------------------------
if [ ! -x .venv-export/bin/python ]; then
  step "creating exporter venv (.venv-export, numpy only)"
  python3 -m venv .venv-export
  .venv-export/bin/pip install -q --disable-pip-version-check numpy
fi
PY=.venv-export/bin/python
mkdir -p build/models
if [ "$TIER" = B ]; then
  Q=models/Qwen3-0.6B; B=https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$HF_QWEN_REV
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do fetch "$B/$f" "$Q/$f"; done
  EXPORT=("$PY" -P scripts/export_model.py hf "$Q" "build/models/$MODEL")
  INPUTS=("$Q/model.safetensors" "$Q/tokenizer.json" "$Q/config.json")
else
  fetch "https://huggingface.co/karpathy/tinyllamas/resolve/$HF_TINY_REV/stories15M.bin" models/tinyllamas/stories15M.bin
  fetch "https://raw.githubusercontent.com/karpathy/llama2.c/$LLAMA2C_REV/tokenizer.bin" models/tinyllamas/tokenizer.bin
  EXPORT=("$PY" -P scripts/export_model.py llama2c models/tinyllamas/stories15M.bin models/tinyllamas/tokenizer.bin "build/models/$MODEL")
  INPUTS=(models/tinyllamas/stories15M.bin models/tinyllamas/tokenizer.bin)
fi
stale=0
[ -s "build/models/$MODEL.model" ] && [ -s "build/models/$MODEL.tok" ] || stale=1
for i in "${INPUTS[@]}" scripts/export_model.py; do [ "$i" -nt "build/models/$MODEL.model" ] && stale=1; done
if [ $stale = 1 ]; then step "exporting $MODEL (Q8_0, roundtrip error asserted per tensor)"; "${EXPORT[@]}" | tail -2; fi
for f in "build/models/$MODEL.model" "build/models/$MODEL.tok"; do
  want=$(awk -v p="$f" '$2 == p { print $1 }' scripts/export.sha256); got=$(sha256sum "$f" | cut -d' ' -f1)
  [ -z "$want" ] || [ "$want" = "$got" ] || echo "${RED}warning: $f differs from the recorded export hash (different numpy?); golden ids may not match${OFF}" >&2
done

# ---- 4. kernel + ISO -------------------------------------------------------------------------------------------------
if [ -w /dev/kvm ] && [ -z "${FORCE_TCG:-}" ]; then KVM=1; else KVM=0; fi
SMP=${SMP:-$([ $KVM = 1 ] && { n=$(nproc); echo $((n < 6 ? n : 6)); } || echo 1)}
blob_mb=$(( ($(stat -c %s "build/models/$MODEL.model") + 1048575) / 1048576 ))
MEM=${MEM:-$(( (2 * (blob_mb + 256) + 511) / 512 * 512 ))}      # >= 2x (model blob + arena); at least 2 GiB
[ "$MEM" -ge 2048 ] || MEM=2048
export SMP MEM   # read by the Makefile (QEMU -smp / -m) and by ref_check.sh

# ---- 5/6. run or test -----------------------------------------------------------------------------------------------
warn_tcg() {
  [ $KVM = 1 ] && return 0
  echo "${RED}############################################################################${OFF}" >&2
  echo "${RED}# KVM is unavailable (or FORCE_TCG=1): QEMU uses TCG software emulation.   #${OFF}" >&2
  echo "${RED}# Everything is correct but SLOW; tokens/s and TTFT shown are NOT           #${OFF}" >&2
  echo "${RED}# representative of the hardware.                                           #${OFF}" >&2
  echo "${RED}############################################################################${OFF}" >&2
}

if [ $MODE = test ]; then
  warn_tcg
  G=tests/golden/$MODEL; [ $KVM = 1 ] || { [ $TIER = B ] && G=tests/golden/${MODEL}_quick; }   # Qwen3 under TCG: short prompt only
  PROMPT=$(cat "$G.prompt"); STEPS=$(cat "$G.steps")
  step "test 1/3: kernel boots headless (serial -> file, timeout) and its token ids must equal the host reference"
  TIMEOUT=$([ $KVM = 1 ] && echo 120 || echo 900) SMP=$SMP scripts/ref_check.sh "$MODEL" "$PROMPT" "$STEPS" \
    "$([ $KVM = 1 ] && echo '-enable-kvm -cpu host' || echo '-cpu max')" || die "kernel != host reference"
  step "test 2/3: token ids must equal the golden ids ($G.ids)"
  if cmp -s build/kernel.ids "$G.ids"; then echo "PASS: $(wc -l < build/kernel.ids) token ids == golden"
  else die "golden mismatch: $(paste build/kernel.ids "$G.ids" | awk '$1!=$2{print "first difference at index " NR-1 ": kernel=" $1 " golden=" $2; exit}')"; fi
  if [ $TIER = B ] && [ -z "${SKIP_CHAT:-}" ] && [ $KVM = 1 ]; then
    step "test 3/3: scripted multi-turn chat over the serial port"
    quiet make -s iso MODEL="$MODEL"
    python3 scripts/chat_test.py build/avx3f8.iso --smp "$SMP" --out build/transcript_test.txt | tail -4 || die "chat test failed (see build/transcript_test.txt)"
  else echo "test 3/3: chat test skipped (needs TIER=B and KVM; SKIP_CHAT=${SKIP_CHAT:-unset})"; fi
  echo "${BLD}ALL TESTS PASSED${OFF}"
  exit 0
fi

step "building kernel + ISO"
quiet make -s iso MODEL="$MODEL"
echo "    build/avx3f8.elf, build/avx3f8.iso (model $MODEL, ${blob_mb} MB blob)"
[ $MODE = build ] && exit 0

warn_tcg
ACCEL=$([ $KVM = 1 ] && echo '-enable-kvm -cpu host' || echo '-cpu max')
step "booting: qemu -M q35 -m ${MEM}M -smp $SMP $ACCEL (Ctrl-A x quits; type /quit inside)"
exec make -s run MODEL="$MODEL" SMP="$SMP" MEM="${MEM}M" QEMU_ACCEL="$ACCEL"
