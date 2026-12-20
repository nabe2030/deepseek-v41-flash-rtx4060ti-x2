# DeepSeek-V4.1-Flash (748B) on 2× RTX 4060 Ti 16GB: fast enough on paper, too slow behind a coding harness

We ran DeepSeek-V4.1-Flash-1214, a 748B mixture-of-experts model released on 2026-12-14, on a consumer PC with two RTX 4060 Ti 16GB cards and 128 GB of RAM, using [Project Maya](https://github.com/mw00/project-maya) as the inference engine.

The officially verified minimum setup for this model is 4× NVIDIA H200 (564 GB of VRAM). Running it on two 16 GB consumer cards worked, and token speed looked good. Coding-agent workloads, however, were far too slow.

Japanese write-up (Qiita): https://qiita.com/nabe2030/items/f14ae7623ed9f4e85bad

## Key findings

| | Result |
|---|---|
| Decode speed, 2 GPUs (TP2) | **20–24 tokens/s**, about 40–58% faster than 1 GPU (14–16 tokens/s) |
| Best two-GPU mode | **Tensor parallel (TP2)**, even over PCIe Gen4 x8 with no NVLink and no P2P |
| AtomicChat's "~15 tokens/s on an RTX 4060 Ti" | Reproduces as only 8–10 tokens/s. The cause is that the app always starts Maya with `--mmap-experts on`; Maya's default (`auto`) is ~1.5× faster. Reported upstream as [atomic-chat-core#179](https://github.com/AtomicBot-ai/atomic-chat-core/issues/179) |
| 1-bit quantization | JamC-QA (Japanese knowledge, 2,309 questions) is within 0.52 points of 2-bit |
| Context length | Works up to 1M tokens. 256K with 2 concurrent sessions is practical |
| **Behind a coding harness** | **Not usable.** GembaBench task 1 took 109 min and scored 0/45. The same 6 Aider Polyglot exercises took 42–65 min |

The main lesson: **for agent use, what matters is how many tokens the model writes per reply, not tokens per second.**
- With thinking on, most replies think up to the 8,192-token cap (6 of 10 replies hit it) before answering.
- With thinking off, it sometimes "thinks in the answer" instead. It keeps writing "Wait", "Actually"… dozens to 300+ times, and a single reply can take 20 minutes.

## Hardware

| Item | Spec |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Ti 16GB × 2 (driver 615.71.09, CUDA 13.4) |
| CPU | AMD Ryzen 5 5600 (6C/12T) |
| RAM | DDR4-3200 32GB × 4 (128 GB) |
| Motherboard | GIGABYTE X570 AORUS PRO WIFI |
| PCIe | Both slots Gen4 x8, direct to the CPU. Resizable BAR off, no GPU-to-GPU P2P |
| SSD | Intel 760p (Gen3 x4) |

The inference server ran as a Kubernetes GPU pod; requests came from a separate machine.

## Models and engines

| Quantization | Source | Size | Experts |
|---|---|---|---|
| IQ2_XXS (2-bit) | AtomicChat GGUF | 249 GB | 132 GB |
| IQ1_M (1-bit) | AtomicChat GGUF | 231.5 GB | 115 GB |
| Maya-XS (~1.6-bit) | Project Maya (`peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF`, rev `af3e71e8`) | 278 GB | 110 GB (larger Q6_K n-gram tables) |

| Engine | Version | Role |
|---|---|---|
| Project Maya | v1.2.19 (context and concurrency tests: v1.2.21) | Main engine |
| AtomicChat engine, equivalent | Maya v1.2.16 + AtomicChat's 133-line patch, started with the same arguments as atomic-chat-core | Reproduces AtomicChat |
| llama.cpp | b13358 | Reference only, not tuned |

All numbers are from the versions listed here. Repeated runs of the same setup vary by 3–4%.

## Results

### Decode speed: 1 GPU vs 2 GPUs

![Decode speed by quantization](figures/fig1_speed_by_quant.png)

| Quant | 1 GPU (4K / 8K) | 2 GPUs, TP2, fastest config (4K / 8K) | JamC-QA |
|---|---|---|---|
| IQ2_XXS | 14.25 / 14.65 | 20.30 / 20.55 | 68.64% |
| IQ1_M | 16.40 / 16.55 | 23.25 / 23.35 | 68.12% |
| Maya-XS | 15.15 / 15.05 | 22.95 / 23.80 (Maya's small DSpark drafter on) | 68.56% |

Measurement conditions:
- The TP2 column is the fastest configuration for each quant (TP2 plus Maya's host-side tuning: THP, SMT CPU lane, `--ssd-cache auto`). For Maya-XS only, Maya's small DSpark drafter was also on, which is why its gain over 1 GPU is larger (51–58%).
- 512 generated tokens, temperature 0, thinking off.
- Mean of the 2nd and 3rd request after start-up.
- A unique prefix on each prompt, so no cache reuse.

### Why AtomicChat is slow: `--mmap-experts on`

![--mmap-experts on vs auto](figures/fig2_mmap_on_auto.png)

atomic-chat-core starts the Maya worker in `src/core/atomic-engine.ts` with these arguments:

```ts
args = ['--pack', '.', '--serve', '--eos', '1', '--profile-readonly',
        '--mmap-experts', 'on',
        '--max-context', String(context), ...]
```

The two modes handle the experts differently:
- **`on`**: experts are read through the page cache or the SSD and never copied into RAM.
- **`auto`** (Maya's default): the most-used experts are copied into RAM first.

Starting plain Maya with `on` reproduces the slowdown. The app has no setting to change this. AtomicChat's own Strata engine path does expose it, as `memory_mode`. On a 128 GB host the gap is large, because nearly all experts fit in RAM; on a 64 GB host it may be smaller.

### Two-GPU modes

![Two-GPU modes](figures/fig3_2gpu_modes.png)

| Mode | Decode (4K / 8K) | Prefill (4K / 8K) |
|---|---|---|
| 1 GPU | 16.40 / 16.55 | 400 / 668 |
| Helper (2nd GPU holds and computes extra experts) | 17.65 / 17.70 | 392 / 654 |
| Layer split (Maya default, 20 layers per GPU) | 20.65 / 20.55 | 434 / 692 |
| **TP2** (`--tp 2`, `MAYA_DS4_TP_GGUF_UNEVEN=1`) | **22.90 / 23.15** | **508 / 716** |
| llama.cpp b13358, 2 GPUs (reference) | 14.57 / 14.75 | 132 / 135 |

These numbers are for IQ1_M with DSpark off and without the host-side tuning, in tokens/s, so TP2 here (22.90) is slightly below the fastest IQ1_M config in the table above (23.25).

- **Helper** gains only ~8% on 16 GB cards, because the first card also holds layer weights (5.9 GB) and has little room left for experts.
- **AtomicChat's DSpark drafter** (~7 GB) costs more VRAM than it saves, so it never helped on these cards.
- **Maya's smaller drafter** (4.25 GB) helped slightly with TP2.

### Context length and two concurrent sessions

![Wait when the prompt cache misses](figures/fig4_ctx_ttft.png)

- **KV cache size**: about 0.93 KB per token per GPU, which comes to 0.97 GB at 1M tokens. A 1,040,654-token prompt answered all three needles correctly, so memory is not the limit.
- **The real limit is the time to first token when the prefix cache misses.**

  | Prompt length | Time to first token |
  |---|---|
  | 255K | 4.3 min |
  | 509K | 10.1 min |
  | 1M | 28 min |

  With a growing prefix (typical harness use), later turns at 120K took about 7 s.
- **Two concurrent sessions** (`--parallel 2`) work, and each session gets its own context. With `--parallel 1`, the harness's side requests (title generation, sub-agents) evicted the main session, which forced a full 2-minute re-read each time.

Launch config used from here on: [`configs/maya-xs-tp2-ctx262144-p2.json`](configs/maya-xs-tp2-ctx262144-p2.json). Use Maya v1.2.21 or later with `--parallel 2`, because v1.2.20 fixed cross-session interference on NVIDIA (#1743).

### Behind a coding harness

Up to this point, everything suggested the setup would work as a daily inference backend for a harness such as OpenCode. Running real tasks through a harness said otherwise.

Test setup:
- **Thinking**: when on, it was capped at 8,192 tokens, as in our other model tests.
- **Refusal-direction mode**: Maya-XS ships an optional mode that removes the model's refusal direction. We tried it on and off. Each row and figure label shows the setting used.

**[GembaBench](https://github.com/nabe2030/gembabench)** (investigate, fix and report tasks on a server, run through OpenCode):

| | Task 1 time | Score (/45) | Decode, median |
|---|---|---|---|
| Maya-XS (thinking on, refusal direction on) | **109.2 min** | **0** | 20.3 tokens/s |
| Strata + Qwen3.8-Flash-Next, same PC, 2 GPUs (range of 3 runs) | 8.4–25.1 min | 37–45 | 35–43 tokens/s |

The investigation itself progressed. At the end, the final report write hit the 16,384-token output cap and was cut off, so no report was written. We stopped the series after task 1.

**Aider Polyglot**, the same 6 exercises:

![Aider Polyglot time](figures/fig5_aider6_time.png)

| Config | Pass (2 tries) | Total | Slowest exercise |
|---|---|---|---|
| DeepSeek 1017, Strata, no thinking (reference) | 3/6 | 27.4 min | 7.3 min |
| Maya-XS, thinking (refusal dir. on, T=0) | 4/6 | 65.3 min | 16.4 min |
| Maya-XS, no thinking (refusal dir. on, T=0) | 4/6 | 43.6 min | 24.7 min |
| Maya-XS, no thinking (refusal dir. off, T=0) | 3/6 | 42.0 min | 26.3 min |
| Maya-XS, no thinking (refusal dir. off, T=1.0, top_p 0.95) | 4/6 | 45.4 min | 20.6 min |

Each config ran once on 6 exercises, so the differences in pass counts are not meaningful.

- **Thinking on**:
  - About 90% of the output was thinking.
  - 6 of 10 replies hit the 8,192-token thinking cap; the other 4 thought for 300–7,300 tokens.
  - A reply that hits the cap takes 7–9 min.
- **Thinking off**:
  - Several exercises finished in 1–3 min (4 of 6 in the T=0 runs, 2 of 6 at T=1.0), faster than DeepSeek 1017.
  - Every config still had one reply that ran about 20 min, with the model reconsidering in the answer text ("Wait", "Actually"…) dozens to 300+ times. The thinking cap does not apply to answer text. Maya's loop guard triggered once in each T=0 run but did not stop the reply, because the wording kept changing.
  - Turning the refusal direction off, or switching to DeepSeek's recommended sampling (T=1.0, top_p 0.95), did not remove it. Which exercise triggers it changes from run to run.

## Takeaway

Token-speed benchmarks fix the output length, so they cannot show this problem. A model writing 8,000–20,000 tokens per reply at 20 tokens/s needs 7–20 minutes per turn.

Before adopting a model as a harness backend, run a few short real tasks with thinking on and look at the reply length and the time per task. An hour is usually enough to tell.

## Repository contents

| Path | Contents |
|---|---|
| `figures/` | The five figures above |
| `data/` | Summary numbers behind each table and figure (CSV) |
| `configs/` | Maya launch config used for the context, concurrency and harness tests |
| `scripts/make_figures.py` | Draws the figures |

Raw logs and harness transcripts are not included.
