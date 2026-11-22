#!/usr/bin/env python3
"""HF transformers greedy reference (fp32, CPU). Usage: ref_hf.py MODEL_DIR OUT_PREFIX N "prompt text"  [--chat]
--chat wraps the prompt in the Qwen3 chat template with thinking disabled. Writes:
  OUT_PREFIX.prompt.txt  the exact text that was tokenized
  OUT_PREFIX.prompt.ids  prompt token ids        OUT_PREFIX.seq.ids  prompt + N greedy tokens (one id per line)"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

d, out, n, text = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tok = AutoTokenizer.from_pretrained(d)
if "--chat" in sys.argv:
    text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
model = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32).eval()
ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
model.generation_config.eos_token_id = None   # always produce exactly N tokens
with torch.no_grad():
    gen = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=0)
open(out + ".prompt.txt", "w").write(text)
open(out + ".prompt.ids", "w").write("\n".join(map(str, ids[0].tolist())) + "\n")
open(out + ".seq.ids", "w").write("\n".join(map(str, gen[0].tolist())) + "\n")
print(f"prompt tokens {ids.shape[1]}, total {gen.shape[1]}")
