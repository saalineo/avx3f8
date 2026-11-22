#!/usr/bin/env python3
"""Export a checkpoint to the avx3f8 model blob + tokenizer blob (formats: see NOTES.md / src/engine/engine.h).

  export_model.py llama2c MODEL.bin TOKENIZER.bin OUT_PREFIX     # tier A (karpathy llama2.c fp32 .bin)
  export_model.py hf HF_DIR OUT_PREFIX [--group=64] [--f32]             # tier B (config.json + safetensors + tokenizer.json; numpy only)
Writes OUT_PREFIX.model and OUT_PREFIX.tok. Run with `python3 -I`.
"""
import json, struct, sys
import numpy as np

ALIGN = 64
DEQ = False    # --f32-deq (diagnostic)
FP32 = False   # --f32: write plain fp32 matrices (quant=32), test ground truth only
FLAG_ROPE_INTERLEAVED, FLAG_QK_NORM, FLAG_TIED = 1, 2, 4
NL = 11  # tensors per layer: att_norm wq wk wv wo q_norm k_norm ffn_norm w1 w2 w3


def al(n): return (n + ALIGN - 1) // ALIGN * ALIGN


def quantize(w, gs, name):
    if FP32 and not DEQ: return f32(w)
    """Q8_0: int8 + per-group fp32 scale along the row. Returns (bytes, max_abs_err)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % gs == 0, f"{name}: cols {cols} not a multiple of group {gs}"
    g = w.reshape(rows, cols // gs, gs)
    s = np.abs(g).max(axis=2) / 127.0
    inv = np.where(s > 0, 1.0 / np.where(s > 0, s, 1), 0).astype(np.float32)
    q = np.clip(np.rint(g * inv[:, :, None]), -127, 127).astype(np.int8)
    deq = q.astype(np.float32) * s[:, :, None]
    err = float(np.abs(deq - g).max())
    bound = float(s.max()) * 0.5 * (1 + 1e-4) + 1e-30
    assert err <= bound, f"{name}: roundtrip err {err} > bound {bound}"
    print(f"  {name:22s} {rows:6d}x{cols:<5d} max|err|={err:.3e} (bound {bound:.3e})")
    if DEQ: return f32(deq.reshape(rows, cols))   # --f32-deq: quantization error of the weights alone, fp32 activations
    qb = q.tobytes()
    return qb + b"\0" * (al(len(qb)) - len(qb)) + s.astype(np.float32).tobytes()


def f32(a): return np.ascontiguousarray(a, dtype=np.float32).tobytes()


def write_model(path, cfg, T, gs):
    """cfg: dim hidden n_layers n_heads n_kv_heads head_dim vocab max_seq rope_theta norm_eps flags.
    T: emb, final_norm, cls|None, layers[]: dict(att_norm wq wk wv wo q_norm|None k_norm|None ffn_norm w1 w2 w3)."""
    d, hd, nh, nkv = cfg["dim"], cfg["head_dim"], cfg["n_heads"], cfg["n_kv_heads"]
    for n in (d, cfg["hidden"], nh * hd):
        assert n % gs == 0, f"dimension {n} not a multiple of group {gs}"
    assert hd % 8 == 0
    L = cfg["n_layers"]
    n_t = 3 + NL * L
    table = [0] * n_t
    hdr_size = 128
    pos = al(hdr_size + 8 * n_t)
    chunks = []

    def put(i, b):
        nonlocal pos
        table[i] = pos
        chunks.append((pos, b))
        pos = al(pos + len(b))

    put(0, quantize(T["emb"], gs, "tok_emb"))
    put(1, f32(T["final_norm"]))
    if T["cls"] is not None: put(2, quantize(T["cls"], gs, "cls"))
    for l, ly in enumerate(T["layers"]):
        b = 3 + NL * l
        put(b + 0, f32(ly["att_norm"]))
        for k, nm in ((1, "wq"), (2, "wk"), (3, "wv"), (4, "wo")): put(b + k, quantize(ly[nm], gs, f"L{l}.{nm}"))
        if ly["q_norm"] is not None: put(b + 5, f32(ly["q_norm"])); put(b + 6, f32(ly["k_norm"]))
        put(b + 7, f32(ly["ffn_norm"]))
        for k, nm in ((8, "w1"), (9, "w2"), (10, "w3")): put(b + k, quantize(ly[nm], gs, f"L{l}.{nm}"))
    total = pos
    hdr = struct.pack("<2I8I3I2fI3Q", 0x46335641, 1, d, cfg["hidden"], L, nh, nkv, hd, cfg["vocab"], cfg["max_seq"],
                      32 if FP32 else 8, gs, cfg["flags"], cfg["rope_theta"], cfg["norm_eps"], 0, hdr_size, n_t, total)
    buf = bytearray(total)
    buf[:len(hdr)] = hdr
    buf[hdr_size:hdr_size + 8 * n_t] = struct.pack(f"<{n_t}Q", *table)
    for off, b in chunks: buf[off:off + len(b)] = b
    open(path, "wb").write(buf)
    print(f"wrote {path}: {total} bytes, {n_t} tensors")


def write_tok(path, typ, pieces, scores, bos, eos, special, b2i=None, merges=None):
    V = len(pieces)
    pool = bytearray(); offs = []
    for p in pieces: offs.append(len(pool)); pool += p
    offs.append(len(pool))
    sec = bytearray(128)
    def add(b):
        o = al(len(sec)); sec.extend(b"\0" * (o - len(sec))); sec.extend(b); return o
    o_offs = add(struct.pack(f"<{V+1}I", *offs))
    o_sc = add(struct.pack(f"<{V}f", *scores)) if typ == 0 else 0
    o_b2i = add(struct.pack("<256I", *b2i)) if typ == 1 else 0
    o_mg = add(np.asarray(merges, dtype="<u4").tobytes()) if typ == 1 else 0
    o_pool = add(bytes(pool))
    sp = [special.get(k, 0xFFFFFFFF) for k in ("im_start", "im_end", "think_start", "think_end", "nl")]
    maxlen = max(len(p) for p in pieces)
    h = struct.pack("<18I", 0x54335641, 1, typ, V, maxlen, bos, eos, *sp, 0 if merges is None else len(merges),
                    o_offs, o_sc, o_b2i, o_mg, o_pool)
    sec[:len(h)] = h
    open(path, "wb").write(sec)
    print(f"wrote {path}: {len(sec)} bytes, vocab {V}, type {typ}")


def llama2c(model, tokf, out):
    raw = open(model, "rb").read()
    dim, hid, L, nh, nkv, vocab, seq = struct.unpack("<7i", raw[:28])
    tied = vocab > 0; vocab = abs(vocab); hd = dim // nh
    a = np.frombuffer(raw, dtype="<f4", offset=28)
    p = 0
    def take(*shape):
        nonlocal p
        n = int(np.prod(shape)); r = a[p:p + n].reshape(shape); p += n; return r
    emb = take(vocab, dim); att = take(L, dim); wq = take(L, nh * hd, dim); wk = take(L, nkv * hd, dim)
    wv = take(L, nkv * hd, dim); wo = take(L, dim, nh * hd); ffn = take(L, dim); w1 = take(L, hid, dim)
    w2 = take(L, dim, hid); w3 = take(L, hid, dim); fin = take(dim)
    p += 2 * seq * (hd // 2)  # freq_cis tables, recomputed by the engine
    cls = None if tied else take(vocab, dim)
    assert p * 4 + 28 == len(raw), "trailing/missing data in llama2.c file"
    gs = 64
    while dim % gs or hid % gs: gs //= 2
    cfg = dict(dim=dim, hidden=hid, n_layers=L, n_heads=nh, n_kv_heads=nkv, head_dim=hd, vocab=vocab, max_seq=seq,
               rope_theta=10000.0, norm_eps=1e-5, flags=FLAG_ROPE_INTERLEAVED | (FLAG_TIED if tied else 0))
    layers = [dict(att_norm=att[l], wq=wq[l], wk=wk[l], wv=wv[l], wo=wo[l], q_norm=None, k_norm=None,
                   ffn_norm=ffn[l], w1=w1[l], w2=w2[l], w3=w3[l]) for l in range(L)]
    write_model(out + ".model", cfg, dict(emb=emb, final_norm=fin, cls=cls, layers=layers), gs)
    t = open(tokf, "rb").read()
    maxlen, = struct.unpack("<i", t[:4]); q = 4; pieces = []; scores = []
    for _ in range(vocab):
        s, n = struct.unpack("<fi", t[q:q + 8]); q += 8
        pieces.append(t[q:q + n]); q += n; scores.append(s)
    assert q == len(t)
    write_tok(out + ".tok", 0, pieces, scores, 1, 2, {})


def bytes_to_unicode():
    """GPT-2 byte<->unicode table used by byte-level BPE vocabularies."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_safetensors(path):
    """Minimal .safetensors reader (8-byte header length, JSON header, raw tensors) -> {name: float32 array}.
    Handles BF16/F16/F32 without torch, so the exporter's venv needs only numpy."""
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]; raw = data[a:b]
        if v["dtype"] == "BF16": t = (np.asarray(raw).view("<u2").astype(np.uint32) << 16).view("<f4")
        elif v["dtype"] == "F16": t = np.asarray(raw).view("<f2").astype(np.float32)
        elif v["dtype"] == "F32": t = np.asarray(raw).view("<f4")
        else: raise SystemExit(f"unsupported tensor dtype {v['dtype']} for {k}")
        out[k] = t.reshape(v["shape"])
    return out


def hf(d, out, gs):
    import os
    cfg = json.load(open(f"{d}/config.json"))
    assert cfg["architectures"][0] in ("Qwen3ForCausalLM", "Qwen2ForCausalLM", "LlamaForCausalLM"), cfg["architectures"]
    dim, nh = cfg["hidden_size"], cfg["num_attention_heads"]
    hd = cfg.get("head_dim", dim // nh)
    qk = cfg["architectures"][0] == "Qwen3ForCausalLM"
    assert not cfg.get("attention_bias", False), "qkv bias is not supported by the engine"
    sd = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"): sd.update(load_safetensors(f"{d}/{f}"))
    g = lambda k: np.asarray(sd[k], dtype=np.float32)
    tied = cfg.get("tie_word_embeddings", False) or "lm_head.weight" not in sd
    L = cfg["num_hidden_layers"]
    layers = []
    for l in range(L):
        p = f"model.layers.{l}."
        layers.append(dict(att_norm=g(p + "input_layernorm.weight"), wq=g(p + "self_attn.q_proj.weight"),
            wk=g(p + "self_attn.k_proj.weight"), wv=g(p + "self_attn.v_proj.weight"), wo=g(p + "self_attn.o_proj.weight"),
            q_norm=g(p + "self_attn.q_norm.weight") if qk else None, k_norm=g(p + "self_attn.k_norm.weight") if qk else None,
            ffn_norm=g(p + "post_attention_layernorm.weight"), w1=g(p + "mlp.gate_proj.weight"),
            w2=g(p + "mlp.down_proj.weight"), w3=g(p + "mlp.up_proj.weight")))
    c = dict(dim=dim, hidden=cfg["intermediate_size"], n_layers=L, n_heads=nh, n_kv_heads=cfg["num_key_value_heads"],
             head_dim=hd, vocab=cfg["vocab_size"], max_seq=cfg["max_position_embeddings"],
             rope_theta=float(cfg["rope_theta"]), norm_eps=float(cfg["rms_norm_eps"]),
             flags=(FLAG_QK_NORM if qk else 0) | (FLAG_TIED if tied else 0))
    assert not cfg.get("rope_scaling"), "rope scaling is not supported by the engine"
    write_model(out + ".model", c, dict(emb=g("model.embed_tokens.weight"), final_norm=g("model.norm.weight"),
                cls=None if tied else g("lm_head.weight"), layers=layers), gs)

    tj = json.load(open(f"{d}/tokenizer.json"))
    vocab = tj["model"]["vocab"]; u2b = {v: k for k, v in bytes_to_unicode().items()}
    V = c["vocab"]
    pieces = [b""] * V
    for tok, i in vocab.items(): pieces[i] = bytes(u2b[ch] for ch in tok)
    sp = {}
    for a in tj["added_tokens"]:
        pieces[a["id"]] = a["content"].encode("utf-8"); sp[a["content"]] = a["id"]
    merges = []
    for m in tj["model"]["merges"]:
        a, b = (m.split(" ") if isinstance(m, str) else m)
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    b2i = [vocab[bytes_to_unicode()[b]] for b in range(256)]
    special = dict(im_start=sp.get("<|im_start|>"), im_end=sp.get("<|im_end|>"), think_start=sp.get("<think>"),
                   think_end=sp.get("</think>"), nl=vocab[bytes_to_unicode()[10]])
    gc = json.load(open(f"{d}/generation_config.json")) if os.path.exists(f"{d}/generation_config.json") else {}
    eos = sp.get("<|endoftext|>", 0xFFFFFFFF)
    write_tok(out + ".tok", 1, pieces, [0.0] * V, 0xFFFFFFFF, eos, {k: v for k, v in special.items() if v is not None}, b2i, merges)
    print("eos ids from generation_config:", gc.get("eos_token_id"), "| specials:", special)


if __name__ == "__main__":
    if "--f32" in sys.argv: sys.argv.remove("--f32"); FP32 = True
    if "--f32-deq" in sys.argv: sys.argv.remove("--f32-deq"); DEQ = FP32 = True
    if len(sys.argv) >= 5 and sys.argv[1] == "llama2c": llama2c(*sys.argv[2:5])
    elif sys.argv[1] == "hf":
        a = [x for x in sys.argv[2:] if not x.startswith("--")]
        hf(a[0], a[1], int(next((x.split("=")[1] for x in sys.argv if x.startswith("--group=")), 64)))
    else: sys.exit(__doc__)
