#!/usr/bin/env bash
# Kernel-vs-host token equality: boots the kernel under QEMU, takes the "IDS:" line from the serial log and
# compares it with build/host_main (same engine sources, run as a Linux program).
# Sampling: TEMP=<milli> TOPK=<k> SEED=<n> in the environment apply to both sides (default greedy).
# usage: scripts/ref_check.sh [MODEL=stories15M] [PROMPT="Once upon a time"] [STEPS=128] [ACCEL="-cpu max"|"-enable-kvm -cpu host"]
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-stories15M}; P=${2:-Once upon a time}; N=${3:-128}
ACCEL=${4:-$( [ -w /dev/kvm ] && echo "-enable-kvm -cpu host" || echo "-cpu max" )}
TIMEOUT=${TIMEOUT:-120}
make -s host >/dev/null
export TOPK=${TOPK:-40} SEED=${SEED:-1} SMP=${SMP:-1}   # SMP: QEMU vCPUs (the kernel uses them all, up to its cap)   # identical defaults on both sides
MK=(ONESHOT=1 MODEL="$M" PROMPT="$P" STEPS="$N" TEMP="${TEMP:-}" TOPK="$TOPK" SEED="$SEED")
make -s iso "${MK[@]}" >/dev/null 2>&1
rm -f build/serial.log
timeout "$TIMEOUT" make -s test "${MK[@]}" TIMEOUT="$TIMEOUT" QEMU_ACCEL="$ACCEL" >/dev/null 2>&1 || true
grep -q '^DONE' build/serial.log || { echo "FAIL: kernel did not finish; tail of serial log:"; tail -5 build/serial.log; exit 1; }
tr -d '\r' < build/serial.log | sed -n 's/^IDS: *//p' | tr ' ' '\n' | grep -E '^[0-9]+$' > build/kernel.ids
build/host_main gen "build/models/$M.model" "build/models/$M.tok" "$P" "$N" 2>/dev/null > build/host.ids
if cmp -s build/kernel.ids build/host.ids; then
  echo "PASS: kernel == host ($(wc -l < build/kernel.ids) token ids; $M; accel: $ACCEL)"
else
  echo "FAIL: kernel ids differ from host"; paste build/kernel.ids build/host.ids | awk '$1!=$2{print "first diff at index " NR-1 ": kernel=" $1 " host=" $2; exit}'; exit 1
fi
grep '^STATS' build/serial.log
