#!/usr/bin/env bash
# Interleaved A/B benchmark of kernel ISOs (same prompt baked in each). Laptop clocks drift between runs, so only
# compare ISOs measured in the same invocation. usage: scripts/bench.sh ROUNDS ITEM [ITEM...]
# ITEM = path.iso or path.iso:CORES (QEMU -smp CORES, default 1).
set -euo pipefail
cd "$(dirname "$0")/.."
R=$1; shift
ACCEL=${ACCEL:-$( [ -w /dev/kvm ] && echo "-enable-kvm -cpu host" || echo "-cpu max" )}
declare -A T P D H
for ((r = 0; r < R; r++)); do
  for iso in "$@"; do
    rm -f build/serial.log
    make -s test ISO="${iso%%:*}" SMP="$([[ $iso == *:* ]] && echo "${iso##*:}" || echo 1)" TIMEOUT=${TIMEOUT:-120} QEMU_ACCEL="$ACCEL" >/dev/null 2>&1 || true
    s=$(tr -d '\r' < build/serial.log | grep '^STATS' || true)
    [ -n "$s" ] || { echo "no STATS from $iso"; exit 1; }
    T[$iso]+="$(sed 's/.*ttft_ms=\([0-9]*\).*/\1/' <<<"$s") "
    P[$iso]+="$(sed 's/.*prefill_tps=\([0-9.]*\).*/\1/' <<<"$s") "
    D[$iso]+="$(sed 's/.*decode_tps=\([0-9.]*\).*/\1/' <<<"$s") "
    H[$iso]=$(tr -d '\r' < build/serial.log | grep '^IDS:' | md5sum | cut -c1-8)
  done
done
med() { tr ' ' '\n' <<<"$1" | grep . | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'; }
printf "%-28s %10s %12s %12s  %s\n" ISO "ttft_ms" "prefill_tps" "decode_tps" "ids-md5"
for iso in "$@"; do printf "%-28s %10s %12s %12s  %s\n" "$(basename "${iso%%:*}")${iso/#*:/:}" "$(med "${T[$iso]}")" "$(med "${P[$iso]}")" "$(med "${D[$iso]}")" "${H[$iso]}"; done
