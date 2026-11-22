# avx3f8 — notes

A freestanding x86-64 kernel that boots under QEMU via Limine, unlocks AVX2/FMA (and AVX512-VNNI when present) in
Ring 0, uses a Q8_0 quantized LLM straight from a boot module, reads prompts from COM1 and streams tokens back.

Run it: `chmod +x scripts/setup_and_run.sh` then `./scripts/setup_and_run.sh` (`--test` for the automated checks).

## Architecture (≤40 lines)

```
Limine (BIOS/UEFI ISO) -> kmain (src/main.c)
  uart.c   COM1 115200 8N1 TX/RX polled, printf (ints/fixed-point only), line reader
  idt.c    own GDT+TSS per CPU (IST1 = #DF stack), IDT 0-31, exceptions dump vector/err/RIP/CS/RFLAGS/RSP/CR2/CR0/CR4 and halt
  cpu.c    CPUID checks -> CR0/CR4/XCR0(+opmask/ZMM if VNNI)/fninit/MXCSR; PIT-calibrated TSC; cpu_enable_simd() is per-CPU
  mem.c    memmap dump, 64 B-aligned bump arena in the largest USABLE region (start rounded up to 2 MiB); mem*() for the compiler
  smp.c    Limine MP: APs get own GDT/TSS/IDT + SIMD unlock, then spin on a padded seq counter; BSP+workers split work, padded acks
  main.c   Limine requests, orchestration, REPL (or the one-shot test generator)
  math.c   av_sqrtf/expf(+AVX2 vector exp)/sinf/cosf/powf, no libm
  engine/  pure C + intrinsics, no platform includes (platform.h is the only shim: alloc/log/rdtsc)
    engine.c    transformer forward: embedding -> per layer {RMSNorm, Q8 quantize, Wq/Wk/Wv, QK-norm, RoPE, fp16 KV store,
                attention tasks, Wo, residual, RMSNorm, W1/W3, SiLU*, W2, residual} -> RMSNorm -> classifier. Prefill in tiles of 8.
    quant.c     Q8_0 kernels: sign/maddubs/madd (AVX2) or vpdpbusd (AVX512-VNNI+VL), runtime dispatched, bit-identical results
    tokenizer.c SentencePiece-style (llama2.c) and byte-level BPE (Qwen) from a blob; ChatML turn builder from blob ids
    chat.c      multi-turn state on the KV cache (history matches HF's template: past turns carry no empty <think> block)
tests/host_main.c compiles engine/ unchanged as a Linux program: reference for the kernel and for all numeric checks
```

Compile split (enforced by `make`, which fails if a vector instruction appears in the first group): `main cpu idt uart mem smp`
are built `-mgeneral-regs-only` (they run before AVX is unlocked and in interrupt context); `math` and `engine/*` are `-O3 -mavx2
-mfma -mf16c`. No float/double crosses from AVX code into non-SIMD code (`uart_printf` is integers only; timings are fixed-point).

Parallelism: `av_parallel(fn, ctx, n, align)` is a hook the platform installs (`smp_parallel` in the kernel). Matmul rows (align 8)
and attention (token, head) tasks are independent, so any split produces **bit-identical** results; verified, not assumed.

## Memory map

- Kernel image: higher half at `0xffffffff80000000` (`linker.ld`: limine requests, text, rodata, data+bss, each page-aligned).
- HHDM: `0xffff800000000000` + phys (Limine base revision 3 maps only usable / bootloader / kernel+modules / framebuffer; mostly
  2 MiB pages, so no extra page tables are built).
- Arena: largest USABLE region from the next 2 MiB boundary (QEMU 2 GiB: phys `0x200000`..~`0x59f00000`, ~1.4 GiB). Holds engine
  state: tile activations, KV cache (fp16, `[layer][kv head][pos][hd]`, 224 MiB at ctx 2048 for Qwen3-0.6B), RoPE tables, scratch.
- Modules (`model`, `tokenizer`, matched by `module_cmdline`) sit in "kernel+modules" memory; the model is used **in place** (page-
  aligned, never copied). Qwen3 Q8 blob: 633 MB.
- Stacks: 256 KiB per CPU from Limine (BSP and APs); #DF IST stack 16 KiB per CPU in `.bss`.

## Blob formats (little endian, every tensor 64-byte aligned; authoritative source: `src/engine/engine.h`, `tokenizer.h`)

Model: `av_header` (128 B: magic `AV3F`, version 1, dim, hidden, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq, quant
(8 = Q8_0, 32 = fp32 test mode), group, flags {1 RoPE interleaved, 2 QK-norm, 4 tied embeddings}, rope_theta, norm_eps, table_off,
n_tensors, total_size) | `u64 table[3 + 11*n_layers]` | tensors. Table: `[0]` tok_emb `[1]` final_norm `[2]` classifier (0 if tied),
then per layer `att_norm wq wk wv wo q_norm k_norm ffn_norm w1(gate) w2(down) w3(up)`. Norms fp32. A Q8_0 matrix is int8
`[rows*cols]` (padded to 64 B) followed by fp32 scales `[rows*cols/group]`; scale = max|w|/127 per group along the row.

Tokenizer: `tok_header` (128 B: magic `AV3T`, type 0 = SentencePiece scores / 1 = byte-level BPE, vocab, max_len, bos, eos, im_start,
im_end, think_start, think_end, newline ids, n_merges, section offsets) | `u32 offs[vocab+1]` | `f32 score[vocab]` (type 0) |
`u32 byte_to_id[256]` + `u32 merges[n][3]={a,b,merged}` (type 1) | piece pool (raw bytes; the exporter undoes GPT-2's byte<->unicode map).

## Adding a model

Supported: dense decoder with GQA, RMSNorm, SwiGLU, RoPE (theta from `config.json`; interleaved or half-split), optional QK-norm,
tied or untied embeddings, `head_dim % 8 == 0`, `dim`, `hidden`, `n_heads*head_dim` divisible by the group (64, or `--group=32`).
1. Download the HF directory, then `python3 scripts/export_model.py hf DIR build/models/NAME [--group=32]`
   (`--f32` writes the fp32 ground-truth variant; `llama2c MODEL.bin TOKENIZER.bin OUT` converts llama2.c files).
2. `make iso MODEL=NAME` and `make run MODEL=NAME`; `scripts/ref_hf.py` + `tests/tierb_check.sh` compare against HF transformers.
3. Pin the downloads in `scripts/setup_and_run.sh` and `scripts/checksums.sha256`; add golden ids under `tests/golden/`.
Not supported yet: QKV bias (Qwen2.5), rope scaling, MoE/MLA/linear attention, chat templates other than ChatML, tokenizers whose
pre-tokenizer differs from Qwen2/3's (e.g. Llama-3's regex).

## Results (KVM, i5-11400H 6C/12T, Qwen3-0.6B Q8_0 g64, 101-token prompt, medians of interleaved runs)

| step | TTFT | prefill tok/s | decode tok/s |
|---|---|---|---|
| bare-metal baseline, token-by-token, 1 core | 3454 ms | 29.2 | 28.3 |
| + tiled prefill (8 tokens) | 1174 | 86.0 | 28.1 |
| + AVX512-VNNI kernels | 994 | 101.6 | 29.4 |
| + fp16 KV cache, sampling | 996 | 101.4 | 30.2 |
| + SMP, 2 / 4 / 6 threads (matmul + attention) | 527 / 314 / 258 | 191 / 321 / 390 | 47.6 / 63.6 / 63.8 |
| 808-token context, 1 -> 6 threads | 10.4 s -> 2.9 s | 77 -> 231 | 22.2 -> 47.5 |

Decode on one core sits at the ~20 GB/s single-thread read ceiling; with 4-6 threads it reaches ~40 GB/s of weight traffic.
Module load (BIOS + Limine + 633 MB ISO read, page-cached, KVM): ~1.5 s; kernel init 0.06-0.11 s.
Evidence: `tests/transcript_stage6.txt` (multi-turn chat), `tests/smp_scaling_stage7.txt`, `tests/golden/`, git history (one commit per
stage / sub-step, each message states what its gate proved).

## Known limits

- **Q8 vs HF:** teacher-forced top-1 agreement with HF fp32 is 98.2% (group 64) / 98.6% (group 32) over 1024 positions, below the 99%
  target; every miss is a near-tie (fp32 gap 0.01-0.32 logits) and weight quantization alone flips the same ties. The fp32-weights
  engine matches HF exactly, and a 5-turn chat matches HF word for word. Quality loss beyond that was not measured (no perplexity).
- Only QEMU was used (KVM for all numbers, TCG for correctness smoke tests). No real hardware; the UEFI half of the ISO is built but
  was never booted. AVX-VNNI (VEX, Alder Lake+) is not implemented (no CPU to test on); those machines use the AVX2 path.
- The 6-thread default is this machine's physical core count. Workers busy-spin, and QEMU `-smp` above the thread count or above the
  host's free cores collapses throughput (12 vCPUs: 35 tok/s). Unused vCPUs still burn host CPU.
- Tokenizer: non-ASCII bytes are treated as letters (no Unicode classes, no NFC); the chat turn builder expects single-line input.
- UART input is polled: bytes typed during generation can be lost (16-byte FIFO). Context 2048 tokens, replies capped at 1024.
- Timing assumes an invariant TSC calibrated against the PIT. Everything runs in Ring 0 without memory protection.
- `make PROMPT=...` (test builds) cannot contain `"` or `\`. TCG numbers are not representative (the script says so loudly).
- Stage 6 "huge pages" was skipped on evidence: Limine already maps the HHDM with 2 MiB pages and kernel decode equals Linux-THP decode.
