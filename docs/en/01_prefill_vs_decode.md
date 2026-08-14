# Note 1: Prefill vs Decode — Two Different Machines

This is the note everything else hangs off. If the causal model here is solid, most of the rest of
inference optimization is a corollary; if it is fuzzy, every other note degenerates into vocabulary.

The claim is simple and, once the arithmetic is in front of you, hard to unsee: **the two phases of
a transformer inference request are bound by different resources, differ by roughly two orders of
magnitude in arithmetic intensity, and therefore respond to opposite interventions.**

This note covers **the mechanics of the two phases**, **arithmetic intensity derived from first
principles**, **the roofline with real accelerator numbers**, **worked decode-step budgets for
Llama 3 8B and 70B**, **why attention has its own separate roofline**, **why TTFT and ITL fixes
oppose each other**, and **the wasted-FLOPs ledger that justifies half of Tier 2**.

!!! info "Provenance"
    Hardware figures are vendor spec-sheet **dense** (non-sparse) numbers. Model dimensions are from
    the published `config.json` of Llama 3 8B / 70B. Engine paths refer to the vLLM V1 engine at the
    v0.9–v0.10 layout.

---

## Part 1: What Actually Happens in Each Phase

### 1.1 The Two Phases, Mechanically

A decoder-only transformer generates autoregressively. Given a prompt of $S$ tokens, the server
does one large forward pass and then many tiny ones.

```mermaid
flowchart LR
    subgraph P ["PREFILL · one pass"]
        P1["S = 2048 tokens<br>enter together"] --> P2["Every weight matrix<br>multiplied by a<br>2048 × d activation"]
        P2 --> P3["KV for all 2048 positions<br>written to cache"]
        P3 --> P4["Logits for the last<br>position only"]
    end
    subgraph D ["DECODE · one pass per token, hundreds of times"]
        D1["1 token per sequence<br>enters"] --> D2["Every weight matrix<br>multiplied by a<br>1 × d activation"]
        D2 --> D3["Read entire KV cache<br>append 1 position"]
        D3 --> D4["Logits → sample → repeat"]
    end
    P4 -.->|"first token · TTFT"| D1
    D4 -.->|"each token · ITL"| D1
```

The structural asymmetry is in the middle box of each column. **Prefill multiplies each weight
matrix by a tall activation matrix. Decode multiplies the same weight matrix by a single vector per
sequence.** The weights read from HBM are identical in both cases. The work extracted from that
read is not.

### 1.2 The Metrics Each Phase Owns

| Metric | Definition | Owned by | Dominant term |
| :--- | :--- | :--- | :--- |
| **TTFT** | Request arrival → first token emitted | Queueing + prefill | Queue wait under load; prefill FLOPs when idle |
| **ITL / TPOT** | Gap between consecutive output tokens | Decode | HBM traffic per step |
| **E2E latency** | Arrival → last token | Both | $\text{TTFT} + (N_{\text{out}} - 1) \times \text{ITL}$ |
| **Throughput** | Output tokens/s across all requests | Decode, mostly | Batch size ÷ step time |
| **Goodput** | Throughput counting only requests that met their SLO | Both | The number that actually matters in production |

The E2E decomposition is worth internalizing because it tells you where optimization effort is
worth spending. For a chat request with a 1,000-token prompt and a 500-token answer, TTFT might be
60 ms and ITL 10 ms, so decode owns $499 \times 10 = 4{,}990$ ms of a 5,050 ms request — **99% of
the wall clock**. For a RAG summarization request with a 30,000-token prompt and a 100-token
answer, prefill owns roughly half. *Which phase to optimize is a property of the traffic, not of
the model*, and that is the first question to ask when handed a performance mandate.

---

## Part 2: Arithmetic Intensity, Derived

### 2.1 The Definition

Arithmetic intensity is the ratio of arithmetic performed to bytes moved between HBM and the chip:

$$
I = \frac{\text{FLOPs}}{\text{bytes moved from HBM}} \quad \left[\frac{\text{FLOP}}{\text{byte}}\right]
$$

It is a property of the *operation*, not the hardware. The hardware contributes one number to
compare it against — the **ridge point**, $\pi / \beta$, peak FLOP/s divided by peak bytes/s. Below
the ridge point you are memory-bound and adding FLOPs buys nothing. Above it you are compute-bound
and adding bandwidth buys nothing.

### 2.2 The Derivation for Transformer Weight Matrices

Take a dense transformer with $P$ parameters stored at $w$ bytes each. Ignore attention for the
moment (Part 5 handles it separately, and Part 5 is where the exceptions live).

A forward pass over $N$ tokens multiplies every parameter by every token exactly once, and a
multiply-accumulate is 2 FLOPs:

$$
\text{FLOPs} = 2PN
$$

The weights must be read from HBM once per forward pass, regardless of $N$:

$$
\text{bytes} = P \cdot w
$$

Therefore

$$
\boxed{\;I = \frac{2PN}{P \cdot w} = \frac{2N}{w}\;}
$$

**The parameter count cancels.** This is the single most useful fact in the note. Arithmetic
intensity does not depend on how big the model is — a 7B and a 700B model have identical intensity
at the same token count. It depends only on **how many tokens ride along with one read of the
weights**, and on the weight dtype.

In bf16, $w = 2$, so $I \approx N$. In FP8, $w = 1$, so $I \approx 2N$.

### 2.3 What $N$ Is In Each Phase

| Phase | $N$ per forward pass | Typical value | $I$ in bf16 |
| :--- | :--- | :--- | ---: |
| Prefill, one request | prompt length $S$ | 512 – 32,768 | 512 – 32,768 |
| Prefill, chunked | chunk size | 512 – 8,192 | 512 – 8,192 |
| Decode, batch $B$ | $B$ (one token each) | 1 – 256 | 1 – 256 |
| Decode with speculation, $k$ drafts | $B \times (k+1)$ | 4 – 1,280 | 4 – 1,280 |

**In decode, arithmetic intensity *is* the batch size.** That single sentence connects Note 1 to
Note 2, Note 5 and Note 8: batching, quantization and speculation are all, mechanically, attempts
to raise $N$ per weight read.

---

## Part 3: The Roofline, With Real Numbers

### 3.1 Ridge Points for Current Accelerators

| Accelerator | BF16 dense (TFLOP/s) | HBM (GB) | HBM BW (TB/s) | **Ridge (FLOP/byte)** |
| :--- | ---: | ---: | ---: | ---: |
| A100 80GB SXM | 312 | 80 | 2.04 | **153** |
| L40S | 362 | 48 | 0.864 | **419** |
| H100 SXM | 989 | 80 | 3.35 | **295** |
| H200 SXM | 989 | 141 | 4.8 | **206** |
| B200 (vendor-quoted) | ~2,250 | 192 | 8.0 | **~281** |
| TPU v5e | 197 | 16 | 0.819 | **241** |
| TPU v5p | 459 | 95 | 2.765 | **166** |
| TPU v6e (Trillium) | 918 | 32 | 1.64 | **560** |

!!! warning "How much to trust this table"
    These are spec-sheet peaks for dense math. Real kernels reach **60–80%** of peak bandwidth and
    **40–70%** of peak FLOP/s, and both figures move with kernel, dtype and library version.
    Blackwell numbers in particular are quoted inconsistently across sources (dense vs sparse, with
    and without FP4), so treat the B200 row as an order of magnitude, not a specification. What
    survives all of that is the *shape* of the conclusion: ridge points cluster in the low hundreds,
    and decode batch sizes cluster in the tens.

Two readings worth having ready:

- **Ridge points are all in the 150–560 band.** Whatever accelerator you are handed, "a few
  hundred FLOP/byte" is the threshold. Decode at batch 32 is nowhere near it on any of them.
- **L40S and TPU v6e have unusually high ridge points** because they pair strong compute with
  modest bandwidth. They are relatively worse at decode than their FLOP number suggests — a
  concrete example of why \$/FLOP is the wrong metric for a decode-heavy fleet ([Note 11](11_cost_modeling.md)).

### 3.2 Placing the Two Phases on the Roofline

```mermaid
flowchart LR
    subgraph RL ["Roofline · H100 · ridge = 295 FLOP/byte"]
        MB["<b>MEMORY-BOUND</b><br>I &lt; 295<br>perf = I × 3.35 TB/s"]
        CB["<b>COMPUTE-BOUND</b><br>I &gt; 295<br>perf = 989 TFLOP/s"]
    end
    D1["Decode B=1<br>I ≈ 1<br><b>0.3% of peak FLOPs</b>"] --> MB
    D32["Decode B=32<br>I ≈ 32<br><b>11% of peak FLOPs</b>"] --> MB
    D256["Decode B=256<br>I ≈ 256<br><b>87% of peak FLOPs</b>"] --> MB
    PF["Prefill S=2048<br>I ≈ 2048<br><b>saturated</b>"] --> CB
```

The fraction of peak FLOP/s a decode step can possibly achieve is $\min(1,\, I/295)$:

| Decode batch | $I$ (bf16) | Fraction of H100 peak FLOP/s | FLOPs left on the floor |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0.3% | 99.7% |
| 8 | 8 | 2.7% | 97.3% |
| 32 | 32 | 10.8% | 89.2% |
| 64 | 64 | 21.7% | 78.3% |
| 128 | 128 | 43.4% | 56.6% |
| 256 | 256 | 86.8% | 13.2% |

This table is the entire economic argument for both **batching** ([Note 2](02_batching.md)) and
**speculative decoding** ([Note 8](08_speculative_decoding.md)). The right-hand column is not
inefficiency to be apologized for; it is inventory to be spent.

### 3.3 The Right Utilization Metric for Each Phase

A trap worth avoiding out loud: **MFU is the wrong metric for decode.**

- **MFU** (Model FLOPs Utilization) = achieved FLOP/s ÷ peak FLOP/s. Meaningful for prefill and for
  training. A decode step at batch 32 has a *theoretical maximum* MFU of 11%, so reporting "our
  decode MFU is 9%" describes a well-tuned server, not a broken one.
- **MBU** (Model Bandwidth Utilization) = (bytes the model must read per step ÷ step time) ÷ peak
  bandwidth. This is the decode metric. A well-tuned decode loop reaches **60–80% MBU**. Below
  ~50%, you are losing time to something other than reading weights — kernel launch overhead,
  collectives, sampling, or scheduler gaps — and that is a *fixable* diagnosis
  ([Note 4](04_diagnostic_playbook.md)).

Being able to say "you want MBU here, not MFU, and here is why the two even differ" is a compact
way to demonstrate the causal model rather than the vocabulary.

---

## Part 4: Worked Budgets on Real Models

Model dimensions used throughout these notes:

| | Llama 3 8B | Llama 3 70B |
| :--- | ---: | ---: |
| Parameters | 8.03 B | 70.6 B |
| Layers | 32 | 80 |
| Hidden size $d$ | 4,096 | 8,192 |
| Query heads | 32 | 64 |
| **KV heads (GQA)** | **8** | **8** |
| Head dim | 128 | 128 |
| bf16 weights | **16.1 GB** | **141.2 GB** |
| **KV bytes/token (bf16)** | **128 KiB** | **320 KiB** |

KV per token is $2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times
\text{bytes}$; the derivation is in [Note 3](03_kv_cache.md).

### 4.1 Llama 3 8B on One H100, Decode Step Budget

The step time floor is total bytes read ÷ bandwidth:

$$
T_{\text{step}} \geq \frac{P w + B \cdot S \cdot \text{KV}_{\text{tok}}}{\beta}
$$

At $B = 32$, $S = 2{,}048$:

| Term | Bytes | Time at 3.35 TB/s |
| :--- | ---: | ---: |
| Weights | 16.1 GB | 4.79 ms |
| KV cache ($32 \times 2048 \times 128$ KiB) | 8.59 GB | 2.56 ms |
| **Total** | **24.7 GB** | **7.36 ms** |

- **ITL floor: 7.4 ms.** At a realistic 70% MBU, **~10.5 ms** — which is what you actually measure.
- **Throughput: $32 / 7.36\,\text{ms} = 4{,}350$ tok/s** theoretical, ~3,000 realistic.
- **FLOPs performed: $2 \times 8.03\text{e}9 \times 32 = 5.1 \times 10^{11}$** in 7.36 ms
  $= 70$ TFLOP/s $= 7\%$ of peak. The chip is 93% idle in arithmetic terms while running flat out.

Contrast with prefill of the same 2,048 tokens: $2 \times 8.03\text{e}9 \times 2048 = 3.3 \times
10^{13}$ FLOPs $= 33$ ms at peak, ~50–70 ms realistically. **Prefill does 2,048× the arithmetic of
one decode step in about 7× the time.**

### 4.2 The Crossover: When KV Traffic Overtakes Weight Traffic

Set the two terms equal:

$$
B \cdot S \cdot \text{KV}_{\text{tok}} = P \cdot w \quad\Longrightarrow\quad B \cdot S = \frac{P w}{\text{KV}_{\text{tok}}}
$$

| Model | $Pw / \text{KV}_{\text{tok}}$ | Crossover $B$ at 2K | at 8K | at 32K | at 128K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Llama 3 8B | 122,500 token·seqs | 60 | 15 | 3.7 | 0.9 |
| Llama 3 70B | 430,000 token·seqs | 210 | 52 | 13 | 3.3 |

Read the last column carefully: **for an 8B model at 128K context, a single sequence's KV cache
already costs more bandwidth per step than all the weights combined.** Batching that workload
raises throughput far more slowly than the batch-size table in §3.2 suggests, because you are
adding KV traffic linearly while the weight term stays fixed. This is the quantitative reason
long-context serving behaves like a completely different workload, and it is the reason
[GQA and MLA](03_kv_cache.md) are bandwidth wins and not merely capacity wins.

### 4.3 Llama 3 70B on 8×H100 (TP=8)

Tensor parallelism divides both weight bytes and KV bytes per GPU by 8, so ratios are unchanged and
absolute times drop:

| Term at $B=32$, $S=8192$ | Per-GPU bytes | Time at 3.35 TB/s |
| :--- | ---: | ---: |
| Weights (141.2 GB / 8) | 17.65 GB | 5.27 ms |
| KV ($32 \times 8192 \times 320$ KiB / 8) | 10.74 GB | 3.21 ms |
| **Total** | **28.4 GB** | **8.48 ms** |

Plus per-layer all-reduce latency, which [Note 7](07_parallelism.md) computes at roughly 0.8–1.6 ms
for this shape. Realistic ITL lands around **14–18 ms**, i.e. 55–70 tok/s per sequence — which
matches published measurements for 70B on 8×H100 well enough to trust the model.

**This is the argument for tensor parallelism in one line: decode is bandwidth-bound, and TP=8 buys
you 8× the aggregate bandwidth.** It is not primarily about fitting the model, and it is emphatically
not about FLOPs.

---

## Part 5: Attention Has Its Own Roofline

Everything above concerns weight matrices. Attention behaves differently, and the difference is
where several important optimizations live.

### 5.1 Decode Attention Is Memory-Bound at Any Batch Size

In a decode step, for each sequence, attention reads that sequence's entire KV cache and performs
one dot product per past token. Per past token per KV head, in bf16:

- Bytes read: $2 \times d_{\text{head}} \times 2 = 4 d_{\text{head}}$ (K and V)
- FLOPs: $2 d_{\text{head}}$ (for $QK^\top$) $+\; 2 d_{\text{head}}$ (for $PV$) $= 4 d_{\text{head}}$

$$
I_{\text{attn}} = \frac{4 d_{\text{head}}}{4 d_{\text{head}}} = 1 \;\text{FLOP/byte (MHA)}
$$

**Intensity 1, against a ridge point of 295.** And critically: **batching does not help.** Each
sequence has a private KV cache, so doubling the batch doubles both the FLOPs and the bytes.
Attention is the part of decode that batching cannot rescue.

### 5.2 GQA and MLA Change This Number Directly

Grouped-query attention has $G = n_{\text{q heads}} / n_{\text{kv heads}}$ query heads share one KV
head. The same KV bytes now feed $G$ dot products:

$$
I_{\text{attn}} = G \;\text{FLOP/byte}
$$

| Scheme | Example | $G$ | $I_{\text{attn}}$ | KV bytes/token, 70B-shaped |
| :--- | :--- | ---: | ---: | ---: |
| MHA | Llama 2 13B | 1 | 1 | 2,560 KiB (at 80 layers, 64 heads) |
| GQA | Llama 3 70B | 8 | 8 | 320 KiB |
| MQA | Falcon, PaLM | $n_q$ (64) | 64 | 40 KiB |
| MLA | DeepSeek-V3 | ~128 effective | ~100+ | ~69 KiB (61 layers, 576-dim latent) |

This is the sharpest way to explain MLA: it is not only a capacity trick. By compressing K and V
into a single low-rank latent that every head expands from, **it raises decode attention's
arithmetic intensity by two orders of magnitude, moving attention from hopelessly memory-bound to
nearly the ridge point.** That is a much stronger claim than "it saves memory," and it is the one
that shows you understand why the design exists.

### 5.3 Prefill Attention Is $O(S^2)$ and Eventually Dominates

Prefill attention FLOPs, with causal masking, are approximately $2 n_{\text{layers}} S^2 d$. Setting
that equal to the weight term $2PS$:

$$
S_{\text{crossover}} \approx \frac{P}{n_{\text{layers}} \cdot d}
$$

| Model | $P / (n_L \cdot d)$ | Attention share of prefill FLOPs at 8K | at 32K | at 128K |
| :--- | ---: | ---: | ---: | ---: |
| Llama 3 8B | ~61,000 tokens | 13% | 54% | 210% |
| Llama 3 70B | ~107,000 tokens | 8% | 31% | 120% |

Below ~8K context, attention is a rounding error in prefill and TTFT is essentially linear in
prompt length. Above ~32K it is the dominant term and TTFT becomes superlinear. **"Is TTFT linear
or quadratic in prompt length?" is answered by comparing $S$ to $P/(n_L d)$** — a clean, derivable
answer to a question that usually gets a hand-wave.

---

## Part 6: Why TTFT and ITL Fixes Oppose Each Other

The two phases contend for the same chip, and every scheduling decision that favours one penalizes
the other.

| Intervention | Effect on TTFT | Effect on ITL | Why |
| :--- | :--- | :--- | :--- |
| Admit a new prefill immediately | ↓ better | ↑ **worse** | The prefill occupies the step; every decoding sequence stalls behind it |
| Delay prefill until decodes drain | ↑ **worse** | ↓ better | Decode steps run uninterrupted |
| Larger decode batch | ↑ worse (longer queue for KV) | ↑ worse | More KV traffic per step; more sequences competing for blocks |
| Larger prefill chunk | ↓ better | ↑ worse | Bigger compute slug inside one step |
| More tensor parallelism | ↓ better | ↓ better | Both phases get more of their bottleneck resource — at higher cost |
| KV quantization | ≈ flat | ↓ better | Cuts the KV term of the decode step |

The middle rows are the reason **chunked prefill** exists. Rather than choosing between "prefill
first" and "decode first," it slices a long prefill into pieces sized to fit alongside decodes in
one step, converting a single 200 ms ITL spike into twenty 10 ms ones. It is a *negotiated
settlement between the two machines*, not a free win — total TTFT rises slightly because the
prefill is spread across more steps. [Note 2](02_batching.md) walks the scheduler code that
implements it.

!!! quote "Say this out loud"
    Prefill and decode differ by about two orders of magnitude in arithmetic intensity, because
    intensity is just tokens-per-weight-read: prefill rides thousands of tokens on one read of the
    weights, decode rides one token per sequence. On an H100 the ridge point is ~295 FLOP/byte, so
    prefill sits well above it and saturates the tensor cores, while decode at batch 32 sits at ~32
    and uses about 11% of the chip's arithmetic. That is why TTFT is a compute-and-queueing problem
    and ITL is a bandwidth problem, why they respond to opposite scheduling decisions, and why the
    ~89% of FLOPs decode leaves idle is exactly the budget speculative decoding spends.

---

## Part 7: The Wasted-FLOPs Ledger

Making the idle capacity explicit turns Tier 2 from a list of techniques into a set of trades
against a known budget. At batch 32 on an H100, a decode step leaves ~880 TFLOP/s unused.

| Technique | What it buys | What it spends | Covered in |
| :--- | :--- | :--- | :--- |
| Larger batch | Throughput, linearly until KV traffic dominates | ITL, TTFT, KV capacity | [Note 2](02_batching.md) |
| Speculative decoding | Per-sequence latency at low batch | Idle FLOPs; nothing else, until the batch is large enough that FLOPs stop being idle | [Note 8](08_speculative_decoding.md) |
| Weight-only INT4 | Weight bytes per step (4×) | Extra FLOPs for dequantization; reverses at high batch | [Note 5](05_quantization.md) |
| FP8 W8A8 | Weight bytes (2×) **and** FLOPs (2×) | Accuracy headroom; needs Hopper or newer | [Note 5](05_quantization.md) |
| KV quantization | KV bytes (2–4×), the term batching cannot amortize | Long-context accuracy | [Note 5](05_quantization.md) |
| GQA / MLA | KV bytes **and** attention intensity | Model architecture — not a serving-time knob | [Note 3](03_kv_cache.md) |
| Chunked prefill | ITL stability | A little TTFT | [Note 2](02_batching.md) |
| Disaggregation | Both, independently tunable | KV transfer cost, fleet complexity | [Note 10](10_disaggregated_serving.md) |

Notice the pattern: **every decode optimization is either "move fewer bytes" or "do more work per
byte moved."** Nothing in the decode column is about making arithmetic faster, because arithmetic
was never the constraint. Being able to state that classification, and to place a novel technique
into it on the spot, is the thing that generalizes to systems you have not seen.

---

## Part 8: Where This Lives in the Code

Paths refer to vLLM's V1 engine. Releases move files; the symbol names are the durable part, so
`grep -r "<symbol>"` if a path has drifted.

| Concern | File | Symbol to look for |
| :--- | :--- | :--- |
| The unified step that mixes prefill and decode | `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule` |
| Per-step token budget (the chunked-prefill knob) | `vllm/config.py` | `SchedulerConfig.max_num_batched_tokens` |
| Batch construction and the forward pass | `vllm/v1/worker/gpu_model_runner.py` | `GPUModelRunner.execute_model` |
| Attention dispatch, prefill vs decode paths | `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionImpl.forward` |
| Where the phase distinction becomes metadata | `vllm/v1/attention/backends/utils.py` | `CommonAttentionMetadata` |
| TTFT / ITL measurement harness | `benchmarks/benchmark_serving.py` | `--metric-percentiles`, or `vllm bench serve` |

The most instructive twenty minutes you can spend in that list is reading `Scheduler.schedule` with
this note open, watching a single token budget get divided between waiting prefills and running
decodes. Every trade-off in Part 6 is a branch in that function.

---

## Common Follow-Up Questions

**1. Why doesn't the parameter count appear in the arithmetic-intensity formula? Doesn't a bigger
model strain memory more?**
Bigger models move more bytes *and* do proportionally more FLOPs, so the ratio is unchanged —
$I = 2N/w$ regardless of $P$. A 7B and a 700B model at batch 32 are both at intensity ~32 and both
use ~11% of an H100's arithmetic. What $P$ changes is the *absolute* step time (a 70B model's decode
step reads ~9× more bytes than an 8B's) and therefore ITL and throughput. Intensity tells you which
resource binds; $P$ tells you how much of it you consume.

**2. If decode is memory-bandwidth-bound, why does tensor parallelism speed it up? You are not
adding bandwidth to a GPU.**
You are adding GPUs, and therefore adding *aggregate* bandwidth. With TP=8, each GPU reads 1/8 of
the weights and 1/8 of the KV heads, so the bytes on each GPU's critical path drop 8×. The cost is
two all-reduces per layer; on NVLink those add roughly 0.8–1.6 ms per step for a 70B-shaped model,
so scaling is sublinear and eventually stops. Over Ethernet instead of NVLink the collective cost
dominates entirely, which is why TP is confined to one NVLink domain ([Note 7](07_parallelism.md)).

**3. Does FP8 change the batch size at which decode becomes compute-bound?**
For true W8A8 (weights *and* activations in FP8), no — and this surprises people. FP8 halves the
bytes, doubling intensity to $2N$; but H100's FP8 tensor cores also double peak FLOP/s, raising the
ridge point from 295 to ~591. Both sides double, so the crossover stays at $N \approx 295$ tokens
per pass. What FP8 buys is a **2× faster memory-bound regime**, not a shift in where that regime
ends. Weight-only INT4 is the opposite case: intensity becomes $4N$ but the GEMM still executes at
bf16 rate after dequantization, so the ridge point is unchanged and the crossover falls to $N
\approx 74$ — which is exactly why W4A16 reverses and becomes *slower* than bf16 at large batch.

**4. Someone reports 9% MFU on a decode-only benchmark and calls it a bug. Are they right?**
No. At batch 32 the theoretical ceiling on decode MFU is $32/295 = 11\%$, so 9% is roughly 80% of
the achievable maximum — a healthy server. The right metric is MBU: bytes the model must read per
step divided by step time, over peak bandwidth. Expect 60–80%. If MBU is also low, *then* there is
a real problem, and the causes are kernel launch overhead, collectives, sampling, or scheduler gaps
rather than anything about the model.

**5. Is TTFT linear or quadratic in prompt length?**
Both, in different regimes. Prefill FLOPs are $2PS$ (linear, weights) plus $\approx 2 n_L S^2 d$
(quadratic, attention). The terms are equal at $S \approx P/(n_L d)$: about 61K tokens for Llama 3
8B and 107K for 70B. Below ~8K context the quadratic term is under 15% and TTFT is effectively
linear; above ~32K it dominates and TTFT curves upward. Under production load, though, both terms
are often smaller than the queue wait, which is why the diagnostic order is queue → prefill kernel,
not the reverse.

**6. A vendor offers a chip with double the FLOPs and the same HBM bandwidth. What happens to your
serving?**
Prefill roughly halves in time; TTFT improves. Decode is unchanged at any realistic batch size,
because you were never using the FLOPs you had — ITL and per-sequence throughput move by
approximately zero. The ridge point doubles, so the batch size needed to become compute-bound
doubles too, which slightly *widens* the speculative-decoding sweet spot. Whether this chip is worth
buying is entirely a question of your prompt-to-generation ratio, and for chat-shaped traffic
(99% of wall clock in decode) the answer is usually no.

**7. Why does one long-context request in a batch slow down every other request in it?**
The decode step is synchronous across the batch: every sequence's token is produced in the same
forward pass, and the step cannot finish until the slowest component does. A 128K-context sequence
contributes ~16 GB of KV reads to an 8B model's step, more than the 16.1 GB of weights, so the step
time roughly doubles — for everyone in the batch. This is why latency isolation in LLM serving is a
memory-bandwidth problem, and why production schedulers cap per-request context or route long
requests to separate pools.

**8. If prefill is compute-bound, why is my GPU only at 45% utilization during prefill?**
First, `nvidia-smi` "GPU utilization" means "a kernel was resident," not "the tensor cores were
busy" — it is nearly useless here; use DCGM's `SM_ACTIVE` and `TENSOR_ACTIVE` or Nsight instead.
Second, prefill is only compute-bound in the aggregate: the attention kernel within it can still be
memory-bound at short contexts, and the gaps between kernels (sampling, Python overhead, small
elementwise ops) are pure latency. Realistic prefill MFU is 40–70%; if you see under 30%, look for
undersized chunks — a `max_num_batched_tokens` of 512 gives intensity 512, above the ridge but with
poor GEMM shapes and high per-step overhead.
