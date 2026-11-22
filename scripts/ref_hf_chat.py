#!/usr/bin/env python3
"""HF transformers multi-turn greedy reference (fp32, thinking disabled, exact HF chat template; history keeps only
reply text). Prints "you> ..." / "bot> ..." in the same format as `host_main chat`.
usage: ref_hf_chat.py MODEL_DIR "msg1" "msg2" ..."""
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

d, msgs = sys.argv[1], sys.argv[2:]
tok = AutoTokenizer.from_pretrained(d)
model = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32).eval()
hist = []
for m in msgs:
    hist.append({"role": "user", "content": m})
    ids = tok.apply_chat_template(hist, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True)["input_ids"]
    with torch.no_grad(): out = model.generate(ids, max_new_tokens=300, do_sample=False)
    reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    print(f"you> {m}\nbot> {reply}", flush=True)
    hist.append({"role": "assistant", "content": reply.strip()})
