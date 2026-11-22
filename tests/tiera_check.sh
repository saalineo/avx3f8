#!/usr/bin/env bash
# Tier A: host_main vs karpathy/llama2.c run.c (temp 0). Needs refs/{run.c,tokenizer.bin} and models/tinyllamas/stories15M.bin.
# fp32 engine must match run.c exactly; the Q8 engine is only compared for top-1 agreement (int8 flips near-ties).
set -euo pipefail
R=refs; M=models/tinyllamas/stories15M.bin; B=build/models; H=build/host_main
mkdir -p $R/build
sed 's|^\(\s*\)char\* piece = decode(tokenizer, token, next);|\1fprintf(stderr, "%d\\n", next);\n&|' $R/run.c > $R/build/run_ids.c
gcc -O3 -o $R/build/run $R/build/run_ids.c -lm
python3 -P scripts/export_model.py llama2c $M $R/tokenizer.bin $B/stories15M >/dev/null
python3 -P scripts/export_model.py llama2c $M $R/tokenizer.bin $B/stories15M_f32 --f32 >/dev/null
rc=0; qt=0; qk=0
while IFS= read -r P; do
  $R/build/run $M -z $R/tokenizer.bin -t 0 -n 256 -i "$P" 2>&1 >/dev/null | grep -E '^[0-9]+$' > build/_r.ids
  KV32=1 $H gen $B/stories15M_f32.model $B/stories15M_f32.tok "$P" 256 2>/dev/null > build/_h.ids
  if cmp -s build/_r.ids build/_h.ids; then echo "PASS fp32 == run.c ($(wc -l < build/_r.ids) ids): $P"; else echo "FAIL: $P"; rc=1; fi
  (echo 1; head -n 255 build/_r.ids) > build/_f.ids
  $H force $B/stories15M.model $B/stories15M.tok build/_f.ids > build/_q.out
  KV32=1 $H force $B/stories15M_f32.model $B/stories15M_f32.tok build/_f.ids > build/_p.out
  read -r k t < <(paste -d' ' build/_q.out build/_p.out | awk '{n++; if($1==$2)k++} END{print k, n}'); qk=$((qk+k)); qt=$((qt+t))
done <<'EOP'
Once upon a time
The little dog wanted
Tom said: "Hi!" café 你好 ☃
A
Lily and Ben went to the park. They saw
EOP
echo "Q8 vs fp32 top-1 agreement on identical inputs: $qk/$qt"
exit $rc
