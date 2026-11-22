# avx3f8

**A bare-metal LLM.** `avx3f8` is a freestanding x86-64 kernel that boots under QEMU via [Limine](https://github.com/limine-bootloader/limine),
unlocks AVX2/FMA (and AVX512-VNNI where available) in Ring 0, loads a quantized language model straight from a boot module, reads your
prompt from the serial port (COM1, `0x3F8`) and streams the reply back token by token. No operating system, no filesystem, no libc.

The default model is **Qwen3-0.6B** (Q8_0). On one 6-core laptop CPU under KVM it reaches **~64 tokens/s** decode and **~390 tokens/s**
prefill, with a first token in **~260 ms** for a 100-token prompt.

```
you> My name is Ada and I love astronomy. Please remember my name.
bot> Ada.
[stats] prompt 28 tok | generated 2 tok | TTFT 279 ms | prefill 100.31 tok/s | decode 14.74 tok/s | history rewrite 46 ms
you> What is my name?
bot> Your name is Ada.
```
(real excerpt, single core; the full multi-turn transcript is in [`tests/transcript_stage6.txt`](tests/transcript_stage6.txt))

## Highlights

- **Everything not needed to run an LLM is gone.** The kernel glue (boot, CPU, UART, memory, IDT, SMP) is ~720 lines; the inference
  engine is plain C with intrinsics and compiles *unchanged* both in the kernel and as a normal Linux test program.
- **Fast by design.** Q8 weights × Q8 activations with AVX2 `maddubs`/`madd` or AVX512-VNNI `vpdpbusd` (runtime dispatch), tiled prefill,
  fp16 KV cache, parallel matmul and attention across cores with a lock-free spin barrier.
- **Verified, not assumed.** Kernel output is compared token-for-token with a hosted build of the same engine; the fp32 engine matches
  llama2.c and Hugging Face transformers exactly; results are bit-identical on 1 to 12 cores. See [Verification](#verification).
- **One command.** `scripts/setup_and_run.sh` fetches pinned and checksummed inputs, builds, and boots.

## Quick start

**Requirements:** Linux on x86-64 (the scripts and Makefile are only tested there), `gcc ld make xorriso qemu-system-x86_64 git curl
python3 (+venv) objdump nm sha256sum timeout`, about 4 GB free disk, a CPU with AVX2 + FMA + F16C, and ideally a writable `/dev/kvm`.
On Debian/Ubuntu:

```sh
sudo apt install build-essential binutils coreutils xorriso qemu-system-x86 git curl python3 python3-venv
```

**Run:**

```sh
chmod +x scripts/setup_and_run.sh
./scripts/setup_and_run.sh
```

The first run downloads Qwen3-0.6B (~1.5 GB), exports it, builds the kernel and an ISO, and boots QEMU into a chat prompt (`you> `).
Re-runs skip everything that is already done. Quit with `/quit` (or `Ctrl-A x`).

What the script does: checks host tools and prints the exact `apt`/`brew` lines for anything missing → fetches Limine at a **pinned
commit** → creates a small venv (numpy only) → downloads the model and tokenizer at **pinned revisions** and verifies their SHA-256 →
exports them to the kernel's blob format → `make iso` → launches `qemu -M q35 -m <≥2×(blob+arena)> -nographic -serial mon:stdio`
with `-enable-kvm -cpu host` if `/dev/kvm` is writable, otherwise `-cpu max` and a loud warning that TCG numbers are not representative.

| Variable / flag | Meaning |
|---|---|
| `--test` | headless self-test, non-zero exit on any mismatch (see [Verification](#verification)) |
| `--build-only` | stop after the ISO is built |
| `TIER=A` | use the toy `stories15M` model instead of Qwen3-0.6B (no chat template) |
| `SMP=n` | QEMU vCPUs (default: `min(6, host CPUs)` with KVM, 1 without) |
| `MEM=<MiB>` | guest RAM override |
| `FORCE_TCG=1` | skip KVM (correct but slow) |
| `SKIP_CHAT=1` | with `--test`, skip the scripted chat |

## Using the REPL

Type a line and press Enter. Replies stream as they are generated; after each one a `[stats]` block shows prompt/generated tokens, TTFT,
prefill and decode tokens/s, arena peak, context use, and the model/tokenizer load addresses. The conversation lives in the KV cache,
so each turn only processes its new tokens.

| Command | |
|---|---|
| `/reset` | forget the conversation (empty the KV cache) |
| `/temp X` | sampling temperature, e.g. `/temp 0.7`; `/temp 0` is greedy (the default) |
| `/seed N` | seed the sampler (same seed, same reply) |
| `/stats` | repeat the last stats plus temperature, seed, kernels in use, KV format, TSC |
| `/quit` | power off QEMU |

Sampling is temperature plus top-k (k = 40) by partial selection; the full vocabulary is never sorted. Backspace, CR, LF and CRLF are
handled, including multi-byte UTF-8 characters.

## Performance

KVM, Intel i5-11400H (6 cores / 12 threads), Qwen3-0.6B Q8_0 (group 64), medians of interleaved runs.

| Configuration (101-token prompt) | TTFT | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| bare-metal baseline, token-by-token, 1 core | 3454 ms | 29.2 | 28.3 |
| + tiled prefill | 1174 ms | 86.0 | 28.1 |
| + AVX512-VNNI kernels | 994 ms | 101.6 | 29.4 |
| + fp16 KV cache | 996 ms | 101.4 | 30.2 |
| + SMP, 2 / 4 / 6 threads | 527 / 314 / 258 ms | 191 / 321 / 390 | 47.6 / 63.6 / 63.8 |
| 808-token context, 1 → 6 threads | 10.4 s → 2.9 s | 77 → 231 | 22.2 → 47.5 |

Decode is memory-bandwidth-bound: one core reads about 20 GB/s, four to six cores about 40 GB/s, which is where it saturates. Module
load (BIOS + Limine reading a 633 MB ISO, page-cached) takes about 1.5 s. Beyond 6 threads performance falls (12 vCPUs: 35 tok/s). Raw
data: [`tests/smp_scaling_stage7.txt`](tests/smp_scaling_stage7.txt). TCG (software emulation) runs the same code correctly at <1 tok/s.

## How it works

```
Limine ─▶ kmain ─▶ uart · idt (per-CPU GDT/TSS) · cpu (CPUID, CR0/CR4/XCR0, TSC) · mem (arena) · smp (APs)
                        └─▶ engine/ (pure C + intrinsics, no platform includes)
                              tokenizer ─▶ chat ─▶ engine ─▶ quant kernels (AVX2 | AVX512-VNNI)  ─▶ sampler ─▶ UART
tests/host_main.c  = the same engine/ compiled as a Linux program (reference for the kernel and for every numeric test)
```

Two compilation groups: the early/interrupt-context files (`main cpu idt uart mem smp`) are built `-mgeneral-regs-only` and `make` fails
if a vector instruction shows up in them; `math.c` and `engine/*` are built `-O3 -mavx2 -mfma -mf16c`. No float crosses from AVX code
into non-SIMD code. The model blob is used in place from the boot module and never copied. Architecture, memory map and both blob
formats are documented in [`NOTES.md`](NOTES.md).

## Make targets

`make all` (ELF) · `make iso` · `make run` · `make test` (headless, serial to `build/serial.log`) · `make host` (hosted harness) ·
`make check-nosimd` · `make clean` (keeps `build/models`) · `make distclean`.
Common variables: `MODEL=qwen3|stories15M`, `SMP`, `MEM`, `THREADS` (worker cap, default 6), `CTX` (context tokens, default 2048),
`NOVNNI=1`, `NOKV16=1`, and for headless runs `ONESHOT=1 PROMPT=... STEPS=... TEMP=... TOPK=... SEED=...`.

## Verification

`./scripts/setup_and_run.sh --test` boots the kernel headless (serial to a file, with a timeout) and checks that its token ids equal the
hosted reference **and** the committed golden ids in [`tests/golden/`](tests/golden), then drives a scripted multi-turn chat over the
serial port. It exits non-zero on any mismatch. Other checks, all runnable by hand:

- `scripts/ref_check.sh` — kernel vs host token ids (greedy and sampled, any core count)
- `build/host_main math | sampletest | prefcheck | chat …` — `expf`/`sinf`/`cosf`/`powf` accuracy against libm doubles (expf within 1 ulp),
  sampler statistics, bitwise tiled-vs-sequential / VNNI-vs-AVX2 / split-vs-unsplit logits
- `tests/tiera_check.sh` — fp32 engine vs llama2.c `run.c`, token-exact
- `scripts/chat_test.py` — REPL scenarios: conversation, sampling, context exhaustion, backspace/CRLF
- `scripts/ref_hf.py`, `scripts/ref_hf_chat.py`, `tests/tierb_check.sh` — comparison with Hugging Face transformers (need a venv with
  `torch` and `transformers`)

What has been shown: the fp32 engine equals llama2.c's `run.c` (5 prompts) and HF transformers (8 prompts, plus a 5-turn chat) exactly;
kernel output equals the host's on KVM and TCG; greedy logits are bit-identical on 1 to 12 vCPUs; a fresh clone goes from nothing to
"ALL TESTS PASSED" in about 9 minutes (download-bound).

## Limitations

- **Quantization:** Q8_0 matches HF's top-1 token on 98.2% (group 64) / 98.6% (group 32) of 1024 teacher-forced positions, below the 99%
  design target; every miss is a near-tie. Quality beyond that was not measured (no perplexity run).
- **Tested only under QEMU** (KVM for all numbers). No real hardware, and the UEFI half of the ISO was built but never booted.
- **CPU:** needs AVX2/FMA/F16C. AVX512-VNNI is used when present; the AVX-VNNI (VEX) form of newer CPUs is not implemented, they use AVX2.
- **Threads:** the 6-thread default is this test machine's physical core count; workers busy-spin and over-subscribing vCPUs hurts.
- **Models:** dense decoders with GQA/RMSNorm/SwiGLU/RoPE only; no QKV bias (so not Qwen2.5), no rope scaling, ChatML template only.
- **Tokenizer:** non-ASCII bytes are treated as letters (no Unicode classes or NFC). Context is 2048 tokens, replies cap at 1024.
- **Serial input** is polled: characters typed during generation can be dropped. Everything runs in Ring 0 without memory protection.

More detail, including how to add a model, in [`NOTES.md`](NOTES.md).

## Credits and licenses

- Boots with [Limine](https://github.com/limine-bootloader/limine) (the bootloader is BSD 2-Clause). `src/limine.h` is its protocol header
  (BSD Zero Clause, notice kept in the file), copied unchanged from the pinned commit.
- Models are downloaded, not redistributed: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and, for the toy tier,
  [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas) with the tokenizer from [llama2.c](https://github.com/karpathy/llama2.c).
  Check each model's own license before use or redistribution.
- **This project has no license file yet.** Choose one before publishing the repository.
