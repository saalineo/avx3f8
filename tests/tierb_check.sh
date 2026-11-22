#!/usr/bin/env bash
# Compare host_main against an HF greedy reference made by scripts/ref_hf.py.
# usage: tests/tierb_check.sh HF_PREFIX MODEL.model TOK.tok [N]      (N = generated tokens, default 128)
set -euo pipefail
P=$1 M=$2 T=$3 N=${4:-128}; H=build/host_main
NP=$(wc -l < "$P.prompt.ids"); S="$P.seq.ids"
# 1. tokenizer: our ids for the exact prompt text must equal HF's
$H enc "$T" "@$P.prompt.txt" > build/_enc.ids
if cmp -s build/_enc.ids "$P.prompt.ids"; then echo "tokenizer: $NP prompt ids identical to HF"; else echo "tokenizer: MISMATCH"; diff build/_enc.ids "$P.prompt.ids" | head -5; fi
# 2. free-running greedy
$H gen "$M" "$T" "@$P.prompt.txt" $((NP + N - 1)) 2>/dev/null | tail -n "$N" > build/_gen.ids
tail -n "$N" "$S" > build/_ref.ids
paste build/_ref.ids build/_gen.ids | awk -v n="$N" '{if($1==$2){ if(!d)run++ } else if(!d){d=NR} ; if($1==$2)m++} END{printf "free-running greedy: %d/%d ids equal; first divergence: %s\n", m, n, d?("token "d-1):"none"}'
# 3. teacher-forced: feed HF sequence, our argmax vs HF next token
head -n $((NP + N - 1)) "$S" > build/_force.ids
$H force "$M" "$T" build/_force.ids > build/_tf.ids
tail -n "$N" "$S" > build/_ref.ids; tail -n "$N" build/_tf.ids > build/_pred.ids
paste build/_ref.ids build/_pred.ids | awk -v n="$N" '$1==$2{m++} END{printf "teacher-forced top-1: %d/%d = %.2f%%\n", m, n, 100*m/n}'
