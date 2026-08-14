# Note 5: Quantization — What Each Kind Actually Buys

"Quantization makes the model faster" is true in the same way "the engine makes the car go" is
true. The useful statement names **which tensor was quantized**, **which resource that frees**, and
**in which regime the win exists** — because at least one common form of quantization makes serving
*slower* in the regime most production servers actually run in.

The organizing idea comes straight from [Note 1](01_prefill_vs_decode.md): decode is
memory-bandwidth-bound, so **for decode, quantization is a bandwidth optimization, not a FLOP
optimization**. Prefill is compute-bound, so for prefill it is the reverse — and only formats with
native low-precision tensor-core support help there at all. Any quantization scheme can be placed
correctly on that grid in about ten seconds.

!!! info "Provenance"
    Format and kernel behaviour described for NVIDIA Hopper (H100/H200); Blackwell adds hardware
    block-scaled FP4 which changes the INT4 story materially, and those claims are flagged where
    they appear. Speedup arithmetic uses the Note 1 model; measured numbers vary ±30% with kernel,
    shape and version.

---

## Part 1: The Grid

Three tensors can be quantized independently, and they free different resources:

| What is quantized | Bytes it removes | Helps prefill? | Helps decode? | Helps capacity? |
| :--- | :--- | :---: | :---: | :---: |
| **Weights only** (W4A16, W8A16) | Weight traffic, per step | ✗ (adds dequant work) | ✓✓ at small batch | ✓ (weights shrink) |
| **Weights + activations** (W8A8 FP8/INT8) | Weight traffic **and** FLOPs | ✓✓ | ✓✓ | ✓ |
| **KV cache** (FP8/INT4 KV) | KV traffic, per step per sequence | ✗ | ✓✓ at long context | ✓✓ (2–4× concurrency) |

And the mapping to what a deployment is short of:

```mermaid
flowchart TD
    Q{"What is the deployment<br>short of?"}
    Q -->|"decode bandwidth<br>at small batch"| A["<b>Weight-only INT4</b><br>AWQ / GPTQ<br>up to ~4× less weight traffic"]
    Q -->|"decode bandwidth<br>and prefill FLOPs"| B["<b>FP8 W8A8</b><br>2× traffic, 2× FLOPs<br><i>the default choice on Hopper+</i>"]
    Q -->|"KV capacity or<br>long-context bandwidth"| C["<b>FP8 KV cache</b><br>2× concurrency<br>2× less KV traffic"]
    Q -->|"HBM capacity to<br>fit at all"| D["<b>Weight-only INT4</b><br>70B in 40 GB"]
    B --> E["Combine: FP8 W8A8 + FP8 KV<br>attacks both terms of the<br>decode step budget"]
    C --> E
```

### The Single Most Important Distinction

**Weight-only quantization does not reduce FLOPs.** The 4-bit weights are dequantized to fp16 inside
the kernel and the matrix multiply executes at fp16 rate. You bought bandwidth and paid a little
compute. **FP8 W8A8 reduces both**, because Hopper's tensor cores execute FP8 natively at 2× the
bf16 rate. That one sentence pair explains every performance difference in this note.

---

## Part 2: The Arithmetic

### 2.1 Pure Decode Steps

Llama 3 8B on one H100, $S = 2048$, KV left in bf16 (step time = bytes ÷ 3.35 TB/s):

| $B$ | bf16 (16.1 GB) | FP8 W8A8 (8.0 GB) | INT4 W4A16 (4.0 GB) | INT4 speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.87 ms | 2.48 ms | 1.28 ms | **3.8×** |
| 8 | 5.51 ms | 3.11 ms | 1.92 ms | 2.9× |
| 32 | 7.36 ms | 4.96 ms | 3.76 ms | **2.0×** |
| 128 | 15.06 ms | 12.67 ms | 11.47 ms | **1.3×** |
| 202 | 21.0 ms | 18.6 ms | 17.4 ms | 1.2× |

**The speedup decays with batch size, and the reason is the KV cache.** Weight-only quantization
shrinks only the fixed term; the KV term grows linearly with $B$ and is untouched. By batch 128 the
KV cache is two-thirds of the bytes, so shrinking the weights 4× buys 30%.

This immediately implies the right combination. Add FP8 KV cache:

| $B$ | bf16 weights + bf16 KV | INT4 weights + **FP8 KV** | speedup |
| ---: | ---: | ---: | ---: |
| 32 | 7.36 ms | 2.48 ms | **3.0×** |
| 128 | 15.06 ms | 6.34 ms | **2.4×** |

**Quantizing weights without quantizing the KV cache leaves most of the win on the table at
production batch sizes.** That is the practical takeaway, and it is one that a "quantization makes
it faster" answer never reaches.

### 2.2 The Regime Where Weight-Only Loses

Everything above assumed a step containing *only* decodes. In a loaded server with chunked prefill,
**most steps also contain prefill tokens**, and the per-step token count is the token budget —
2,048 or 8,192, not the decode batch size. That is far above the ridge point, so the step is
**compute-bound**, and in the compute-bound regime:

| Format | Per-step compute for 2,048 tokens (8B) | Why |
| :--- | ---: | :--- |
| bf16 | 33 ms at peak, ~66 ms at 50% MFU | Baseline fp16 tensor-core GEMM |
| FP8 W8A8 | **17 ms at peak** | Native FP8 tensor cores, 2× rate |
| INT4 W4A16 | **50–83 ms** (1.5–2.5× worse than bf16) | Dequantize-in-kernel; no INT4 tensor-core path; Marlin-class kernels narrow but do not close the gap |

So the honest summary, which is more useful than a single number:

> **Weight-only INT4 is a latency optimization for small-batch, decode-dominated serving. On a
> saturated multi-tenant server with chunked prefill, it is frequently a throughput regression.**
> FP8 W8A8 wins in both regimes and is the default on Hopper and later.

!!! warning "A nuance worth stating before you get caught on it"
    The textbook roofline crossover — decode becomes compute-bound at ~295 tokens per pass in bf16,
    ~74 for W4A16 — is derived for the **weight GEMM in isolation**. Once real KV traffic is
    included, a pure-decode step stays memory-bound well past those batch sizes, because KV bytes
    grow with $B$ while FLOPs grow at the same rate. The place W4A16 actually loses is not "large
    decode batch"; it is **steps containing prefill**. Saying that precisely is a much stronger
    answer than quoting the crossover number.

### 2.3 Blackwell Changes the INT4 Story

Hopper has no 4-bit tensor-core path, which is the entire reason W4A16 pays a compute penalty.
Blackwell adds hardware support for block-scaled 4-bit formats (NVFP4/MXFP4), where the multiply
executes at low precision rather than being dequantized first. On that hardware the "weight-only
quantization does not reduce FLOPs" claim stops holding, and 4-bit becomes a W4A4-style win in both
regimes. **Flagging that this is hardware-generation-dependent is more valuable than any specific
speedup number**, since the published figures for these formats are still moving.

---

## Part 3: The Formats

| Format | Bits | Range/structure | Where used | Hopper tensor cores |
| :--- | ---: | :--- | :--- | :---: |
| **FP8 E4M3** | 8 | ±448, finer mantissa | Weights, activations, KV | ✓ native, 2× |
| **FP8 E5M2** | 8 | ±57344, wider exponent | Gradients; occasionally KV | ✓ native |
| **INT8** | 8 | Uniform, needs good scales | Weights + activations (SmoothQuant) | ✓ native, 2× |
| **INT4 (group-wise)** | 4 + scales | Group of 64/128 shares a scale | Weights only (GPTQ/AWQ) | ✗ dequant to fp16 |
| **NF4** | 4 | Information-theoretically optimal for normal weights | QLoRA fine-tuning | ✗ — poor serving throughput |
| **MXFP4 / NVFP4** | 4 + block scale | Hardware block scaling | Blackwell+ | Blackwell only |

**Scale granularity is where accuracy actually lives**, and it is a better thing to discuss than bit
width: per-tensor is cheapest and worst; per-channel (one scale per output channel) is the common
compromise; per-group (one per 64–128 elements along the reduction axis) is what makes INT4 viable
at all. Finer granularity costs a little memory and kernel complexity, and buys most of the accuracy
back.

---

## Part 4: The Methods

### 4.1 Weight-Only: GPTQ and AWQ

Both solve "pick 4-bit weights that minimize output error," and differ in how:

| | **GPTQ** | **AWQ** |
| :--- | :--- | :--- |
| Principle | Layer-wise second-order error compensation (Hessian-based, from OBQ) | Activation-aware per-channel scaling: protect the ~1% of channels with the largest activation magnitude |
| Calibration | ~128 sequences; solves and updates remaining weights column by column | ~128 sequences; searches a per-channel scale, no weight updates |
| Cost to produce | Minutes to hours | Minutes |
| Typical accuracy | Slightly better at 3-bit; comparable at 4-bit | Comparable at 4-bit; more robust to calibration set |
| Serving kernels | GPTQ-Marlin (fast) | AWQ-Marlin (fast) |

The insight both share, and the one worth stating: **weight importance is determined by the
activations that will multiply them, not by the weight magnitudes.** A small weight in a channel
that sees large activations matters more than a large weight in a dead channel. AWQ makes that
explicit; GPTQ arrives at it through the Hessian, which is an activation second-moment in disguise.

### 4.2 Weight + Activation: The Outlier Problem and SmoothQuant

Activations cannot simply be rounded to INT8: transformer activations contain systematic outlier
channels, 10–100× larger than the median, concentrated in a few dimensions and persistent across
tokens. A per-tensor scale sized for the outliers destroys resolution for everything else.

**SmoothQuant** migrates the difficulty from activations into weights, which tolerate it because
they have no outliers:

$$
Y = (X \, \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \, W), \qquad s_j = \frac{\max|X_j|^{\alpha}}{\max|W_j|^{1-\alpha}}
$$

Mathematically an identity; numerically it flattens the activation dynamic range and mildly
sharpens the weights', with $\alpha \approx 0.5$ balancing the two. FP8 largely sidesteps the whole
problem — a floating-point format has an exponent, so it handles a wide dynamic range natively,
which is why FP8 W8A8 is usually near-lossless out of the box while INT8 W8A8 needs SmoothQuant to
get there.

### 4.3 KV Cache Quantization

The one that directly attacks the term batching cannot amortize:

| KV dtype | KV/token (8B) | Concurrency at 8K | Decode KV traffic | Accuracy risk |
| :--- | ---: | ---: | ---: | :--- |
| bf16 | 128 KiB | 50 | 1× | none |
| **FP8 E4M3** | 64 KiB | 101 | 0.5× | small, grows with context |
| INT4 grouped | ~36 KiB | ~180 | ~0.28× | significant at long context |

Two properties make KV quantization behave differently from weight quantization, and both are worth
raising unprompted:

1. **Errors accumulate over the sequence.** A quantized key written at position 100 is read at every
   subsequent decode step. Damage compounds with generation length in a way that weight
   quantization's does not.
2. **Keys are more sensitive than values.** Keys go through a softmax, which amplifies small
   perturbations near the top of the distribution; values are averaged, which attenuates noise.
   Asymmetric schemes — finer scales or higher precision for K, coarser for V — exploit exactly this.

The practical consequence: **evaluate KV quantization at your p99 context length, not at 2K.** A
scheme that is lossless on short chat is often visibly degraded on 32K retrieval, and a 2K
evaluation will not show it.

---

## Part 5: Evaluating Quality Honestly

### 5.1 Perplexity Is Necessary and Nowhere Near Sufficient

Perplexity on WikiText is the standard reported metric and it is a weak detector. It averages over
a distribution dominated by easy, high-probability tokens, so a quantization that damages
low-probability reasoning paths barely moves it. Regressions of several points on MMLU or GSM8K
routinely accompany perplexity changes in the third decimal place.

### 5.2 The Evaluation Ladder

| Tier | Method | Catches | Cost |
| :--- | :--- | :--- | :--- |
| 0 | Perplexity | Gross breakage — a broken scale, a bad kernel | Minutes |
| 1 | **KL divergence vs. fp16 logits on held-out prompts** | Distribution shift *before* it shows in any benchmark. The most sensitive cheap signal | Minutes |
| 2 | Task suite: MMLU, GSM8K, HumanEval, IFEval | Reasoning, code, instruction-following degradation | Hours |
| 3 | **Long-context: RULER / needle-in-a-haystack at your p99 length** | KV-quantization damage, which tiers 0–2 miss entirely | Hours |
| 4 | Production A/B with preference scoring | What the other tiers cannot: whether users notice | Days |

Tier 1 deserves emphasis because it is underused and cheap. Comparing the full output distribution
against the fp16 reference on the same prompts detects changes long before an aggregate benchmark
score moves, and it needs no labels.

### 5.3 A Regression Checklist Worth Having Ready

- Evaluate at the **context lengths and sampling parameters you actually serve**, not the defaults.
- Test the **quantized checkpoint in the serving engine**, not in the quantization library — the
  kernel differs and so can the numerics.
- Include **long-generation** cases; some failures only manifest after a few hundred tokens.
- Watch **format-following and refusal behaviour**, which degrade earlier than raw accuracy and are
  what users notice first.
- Track **output length distribution** — a quantized model that starts rambling costs money
  regardless of whether it is "correct."

---

## Part 6: In Practice

```bash
# FP8 W8A8 — on-the-fly weight quantization, no calibration needed for weights.
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization fp8

# Pre-quantized checkpoint (produced by llm-compressor), plus FP8 KV cache.
vllm serve neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8 \
    --kv-cache-dtype fp8

# Weight-only INT4 for small-batch, latency-sensitive serving.
vllm serve TheBloke/Llama-3-8B-AWQ --quantization awq_marlin

# Confirm what the engine actually chose — it may silently pick a different kernel.
curl -s localhost:8000/v1/models | jq
```

| Concern | File | Symbol |
| :--- | :--- | :--- |
| Quantization method registry | `vllm/model_executor/layers/quantization/__init__.py` | `QUANTIZATION_METHODS` |
| FP8 linear layers and scales | `vllm/model_executor/layers/quantization/fp8.py` | `Fp8LinearMethod` |
| INT4 serving kernels | `vllm/model_executor/layers/quantization/gptq_marlin.py` | `GPTQMarlinLinearMethod` |
| Checkpoint-driven schemes | `vllm/model_executor/layers/quantization/compressed_tensors/` | `CompressedTensorsConfig` |
| KV cache dtype plumbing | `vllm/config.py` | `CacheConfig.cache_dtype` |
| Producing quantized checkpoints | — | `llm-compressor` (`GPTQModifier`, `SmoothQuantModifier`) |

!!! quote "Say this out loud"
    For decode, quantization is a bandwidth optimization, not a FLOP optimization — decode reads all
    the weights to produce one token per sequence, so halving the weight bytes nearly halves the step
    time while the FLOPs were never the constraint. That is why weight-only INT4 gives ~3.8× at batch
    1 but only ~1.3× at batch 128: it shrinks the fixed weight term while the KV term, which grows
    with batch, is untouched — so the right pairing is weight quantization plus FP8 KV cache. FP8
    W8A8 is different in kind because Hopper executes FP8 natively: it halves the bytes *and* doubles
    the FLOPs, so it helps prefill too. Weight-only INT4 does the opposite to prefill — the weights
    are dequantized to fp16 inside the kernel — so on a loaded server where most steps contain
    prefill tokens, INT4 is often a throughput regression, not a win.

---

## Common Follow-Up Questions

**1. Why is quantization a bandwidth win in decode rather than a FLOP win?**
Because decode reads every weight to produce one token per sequence, so the step time is
bytes ÷ bandwidth, and the FLOPs are ~11% of what the chip could do at batch 32. Halving the weight
bytes nearly halves the step time; halving the FLOPs would change nothing. The exception is FP8 on
Hopper, where the tensor cores run FP8 at 2× the bf16 rate, so you get both — which is why FP8
helps prefill and weight-only INT4 does not.

**2. When does INT4 make serving slower?**
When the step is compute-bound, which on a loaded server means any step containing prefill tokens —
and with chunked prefill that is most steps. The 4-bit weights are dequantized to fp16 inside the
kernel and the GEMM runs at fp16 rate plus dequantization overhead, so a prefill-containing step is
1.5–2.5× slower than bf16. INT4 is therefore right for small-batch, decode-dominated, latency-bound
serving and often wrong for a saturated throughput-oriented deployment. On Blackwell, with hardware
block-scaled FP4, this reverses again.

**3. FP8 or INT8 for W8A8?**
FP8 on Hopper and later, essentially always. Both have 2× tensor-core throughput, but FP8 has an
exponent field, so it absorbs the transformer activation outliers that force INT8 to use
SmoothQuant and careful per-channel calibration. FP8 weight quantization is usually near-lossless
with no calibration at all. INT8 remains relevant on hardware without FP8 support — Ampere and
earlier, and some accelerators — where SmoothQuant is the standard route.

**4. We quantized weights to INT4 and throughput barely moved. Why?**
Most likely the KV cache. At batch 128 and 2K context, KV is about two-thirds of the bytes read per
step, so shrinking the weights 4× cuts total traffic by only ~30%. Quantize the KV cache to FP8 as
well and the win returns. Second candidate: the steps are compute-bound because prefill tokens are
in them, in which case INT4 is actively costing you. Third: the engine fell back to a slow kernel —
check that a Marlin-class kernel was selected rather than a generic dequantize path.

**5. How do you catch a quantization regression that benchmarks miss?**
KL divergence between the quantized and fp16 output distributions on held-out prompts, which moves
long before any aggregate score does and needs no labels. Then evaluate at the context lengths you
actually serve — KV-cache quantization degrades with context, so a 2K evaluation is blind to a 32K
problem — and check format-following and refusal behaviour, which degrade before raw accuracy and
are what users notice. Finally, test in the serving engine rather than the quantization library,
because the kernels and numerics differ.

**6. Why is the KV cache more delicate to quantize than the weights?**
Two reasons. Errors accumulate: a key quantized at position 100 is read at every subsequent decode
step, so damage compounds with generation length, which weight error does not. And keys pass
through a softmax that amplifies perturbations near the top of the distribution, whereas values are
averaged and so attenuate noise — which is why asymmetric schemes give keys finer scales or higher
precision than values.

**7. Does quantization change the batch size at which decode becomes compute-bound?**
For W8A8 FP8, no: the bytes halve and the ridge point doubles because FP8 tensor cores are 2× faster,
so the crossover stays at ~295 tokens per forward pass. For weight-only INT4 the ridge point is
unchanged — the GEMM still runs at fp16 rate — while intensity quadruples, so the weight-GEMM
crossover falls to ~74. In practice KV traffic keeps a pure-decode step memory-bound well past both
numbers, so the crossover that actually matters is about whether the step contains prefill, not
about the decode batch size.

**8. Rank the quantization options for a fleet serving 70B with mixed chat and long-document
traffic.**
FP8 W8A8 first: it is near-lossless, needs no calibration, helps both phases, and roughly halves
weight memory, which may let you drop from TP=8 to TP=4 — a larger cost win than the speedup itself.
FP8 KV cache second, because the long-document traffic is where KV dominates the step and where
concurrency is capped; evaluate it on long-context tasks specifically. Weight-only INT4 last and
probably not at all: this fleet is throughput-oriented with substantial prefill, which is precisely
the regime where INT4 regresses.
