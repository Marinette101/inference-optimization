# LLM Inference Optimization: Problem Statement and Curriculum

An H100 can do roughly 989 trillion bf16 floating-point operations per second and can read from its
own memory at 3.35 terabytes per second. Divide the two and you get a number that explains most of
what follows: **295 FLOPs per byte**. Feed that chip work with a lower ratio of arithmetic to data
movement, and the tensor cores idle while the memory system runs flat out. Feed it work with a
higher ratio and the memory system idles while the tensor cores saturate.

Transformer inference does both, alternately, within a single request.

Processing a 2,000-token prompt performs ~2,000 tokens' worth of arithmetic against one read of the
weights: an intensity of ~2,000, comfortably compute-bound. Generating the next token performs one
token's worth of arithmetic against the *same* full read of the weights: an intensity of ~1,
catastrophically memory-bound. Batch 32 requests together and it becomes ~32 — still nine times
below the ridge point, still leaving roughly 89% of the chip's arithmetic capacity unused.

That is the whole subject. **Prefill and decode are two different machines that happen to share a
chip.** Nearly every technique in these notes — continuous batching, chunked prefill,
PagedAttention, GQA, FP8, speculative decoding, prefill/decode disaggregation — is a response to
one of the two, and several of them help one at the direct expense of the other.

These notes are built to answer questions of the form *"TTFT is too high on this deployment — what
do you look at?"* with a reasoning chain rather than a vocabulary list.

!!! info "Provenance and honesty policy"
    Hardware figures are vendor spec-sheet numbers for **dense** (non-sparse) math, cited inline;
    real kernels reach 60–80% of them, and that gap is itself a diagnostic signal. Engine internals
    describe the **vLLM V1** engine at the v0.9–v0.10 source layout — symbol names are given
    alongside file paths because paths move between releases. Where a number is hardware- or
    version-dependent, it is labelled with a range rather than smoothed over.

---

## Part 1: Four Organizing Principles

Four ideas generate almost every result in these notes. If you internalize only these, you can
re-derive most of the rest at a whiteboard.

```mermaid
flowchart TD
    A["⚡ Inference Performance"] --> B["Principle 1<br>Arithmetic intensity ≈<br>tokens per forward pass"]
    A --> C["Principle 2<br>Batching amortizes weights,<br>never the KV cache"]
    A --> D["Principle 3<br>Capacity sets concurrency,<br>bandwidth sets speed"]
    A --> E["Principle 4<br>TTFT, ITL, throughput and cost<br>are four different objectives"]

    B --> B1["prefill ≈ 2000 → compute-bound<br>decode ≈ batch size → memory-bound<br>ridge point ≈ 295 on H100"]
    C --> C1["weights: read once per step<br>KV cache: read per sequence<br>→ long context defeats batching"]
    D --> D1["HBM capacity − weights = KV budget<br>KV budget ÷ per-seq KV = max concurrency"]
    E --> E1["larger batch: throughput ↑, ITL ↑<br>chunked prefill: TTFT ↑ slightly, ITL ↓<br>every knob is a trade, not a win"]
```

### Principle 1: Arithmetic Intensity Is Approximately Tokens Per Forward Pass

For the weight-matrix work that dominates a transformer, a forward pass over $N$ tokens performs
about $2PN$ FLOPs against $P \cdot w$ bytes of weight traffic, where $P$ is the parameter count and
$w$ the bytes per weight. The arithmetic intensity is

$$
I = \frac{2PN}{P \cdot w} = \frac{2N}{w}
$$

The parameter count cancels. In bf16 ($w = 2$) this collapses to $I \approx N$: **the arithmetic
intensity of a forward pass is, to within a factor of two, just the number of tokens in it.**
Prefill puts thousands of tokens in a pass. Decode puts one token per sequence, so $N$ equals the
batch size. Same weights, same kernel, same chip, two orders of magnitude apart in the only
variable that matters. [Note 1](01_prefill_vs_decode.md) derives this properly and puts real
roofline numbers on it.

### Principle 2: Batching Amortizes Weights, Never the KV Cache

Increasing the batch size from 1 to 64 does not increase weight traffic at all — the same weights
serve every sequence in the step. That is why decode throughput looks nearly free as batch grows.
But each sequence owns a *private* KV cache, so KV traffic scales linearly with batch size and with
context length. Past a certain point the KV term dominates the step time and batching stops buying
throughput.

For Llama 3 8B at 8K context, KV traffic overtakes weight traffic at a batch size of about **15**;
for Llama 3 70B at 32K context, at about **13**. Everything about long-context serving follows from
this crossover, and it is why GQA, MLA and KV-cache quantization are bandwidth optimizations rather
than merely capacity ones
([Note 3](03_kv_cache.md), [Note 5](05_quantization.md)).

### Principle 3: Capacity Sets Concurrency, Bandwidth Sets Speed

Two different properties of HBM govern two different things, and confusing them is the most common
diagnostic error.

- **Capacity** (GB) determines *how many sequences you can hold*: `(HBM × utilization − weights) ÷
  KV bytes per sequence`. Exceed it and the scheduler preempts or queues, which shows up as a TTFT
  cliff, not as slow tokens.
- **Bandwidth** (TB/s) determines *how fast each decode step runs*. It is unaffected by how many
  sequences are waiting.

A deployment can be capacity-starved and bandwidth-idle at the same time, and the fix for one is
not the fix for the other. [Note 4](04_diagnostic_playbook.md) is organized around telling them
apart from the metrics you can actually see.

### Principle 4: There Is No Single "Performance" Number

TTFT, inter-token latency, throughput, and cost per token are four objectives that move
differently — sometimes in opposite directions — under the same knob.

| Knob | TTFT | ITL | Throughput | Cost/token |
| :--- | :--- | :--- | :--- | :--- |
| Larger batch | ↑ worse | ↑ worse | ↑ better | ↓ better |
| Chunked prefill | ↑ slightly worse | ↓ better | ≈ flat | ≈ flat |
| FP8 weights+activations | ↓ better | ↓ better | ↑ better | ↓ better |
| INT4 weight-only | ↓ better at low batch | ↓ better at low batch | **↓ worse** at high batch | depends on batch |
| Speculative decoding | ≈ flat | ↓ better at low batch | **↓ worse** at high batch | depends on batch |
| Prefix caching | ↓↓ much better when prefixes shared | ≈ flat | ↑ better | ↓ better |
| More tensor parallelism | ↓ better | ↓ better | ↑ sublinearly | ↑ **worse** |

The last two rows are where interview conversations usually go, because they are the ones where the
naive answer ("it's faster, so use it") is wrong. Notes [5](05_quantization.md),
[7](07_parallelism.md) and [8](08_speculative_decoding.md) each spend most of their length on the
crossover point.

---

## Part 2: The Request Lifecycle, With the Bottleneck Labelled at Each Stage

This is the picture to have in mind when someone hands you a latency complaint. Each box is a place
time can go, and each has a different fix.

```mermaid
flowchart TD
    REQ["Request arrives"] --> TOK["Tokenization<br><i>host CPU · µs–ms</i>"]
    TOK --> QUEUE["Scheduler queue<br><i>waits for KV blocks + token budget</i>"]
    QUEUE --> PFX{"Prefix cache hit?"}
    PFX -->|hit| PART["Skip cached blocks<br><i>TTFT ∝ uncached tokens only</i>"]
    PFX -->|miss| PART
    PART --> PREFILL["<b>Prefill</b><br>compute-bound · O(S²) attention<br><i>sets TTFT</i>"]
    PREFILL --> DEC["<b>Decode step</b><br>memory-bound · reads all weights + all KV<br><i>sets ITL</i>"]
    DEC -->|"not EOS"| DEC
    DEC --> DONE["Detokenize · stream out"]

    QUEUE -.->|"KV exhausted"| PREEMPT["Preemption / recompute<br><i>TTFT cliff, ITL spikes</i>"]
    PREEMPT -.-> QUEUE
```

Two observations that this diagram makes obvious and that prose tends to hide:

1. **TTFT is a queueing metric before it is a compute metric.** The prefill kernel is usually the
   smaller half of TTFT under load. Time spent waiting for KV blocks and for a slot in the token
   budget dominates once the server is busy, which is why "TTFT is high" is answered by looking at
   queue depth and preemption counters *first*, not at the GPU.
2. **ITL is a per-step property multiplied by nothing.** Every decode step in a batch pays the same
   weight-read cost, so a single long-context sequence in the batch slows down every other sequence
   in it. Fairness and latency isolation are memory-bandwidth problems in disguise.

---

## Part 3: Curriculum Structure

| Note | Filename | Key topics |
| :--- | :--- | :--- |
| **[1. Prefill vs Decode](01_prefill_vs_decode.md)** | [`01_prefill_vs_decode.md`](01_prefill_vs_decode.md) | Arithmetic intensity derived; roofline with H100/H200/A100/TPU numbers; why TTFT and ITL have opposing fixes; the wasted-FLOPs argument that justifies speculative decoding |
| **[2. Batching](02_batching.md)** | [`02_batching.md`](02_batching.md) | Static → continuous → chunked prefill; the throughput/latency surface with numbers; head-of-line blocking; vLLM's V1 scheduler loop line by line; what my three-configuration benchmark grid was actually sampling |
| **[3. KV Cache](03_kv_cache.md)** | [`03_kv_cache.md`](03_kv_cache.md) | The size formula derived and applied to 8B/70B/MLA; max-concurrency arithmetic; fragmentation and PagedAttention; prefix caching; MQA/GQA/MLA savings computed |
| **[4. Diagnostic Playbook](04_diagnostic_playbook.md)** | [`04_diagnostic_playbook.md`](04_diagnostic_playbook.md) | Decision trees for high TTFT, high ITL, low throughput, high cost — each leaf with the confirming measurement and the fix's trade-off. The note to reread before the interview |
| **[5. Quantization](05_quantization.md)** | [`05_quantization.md`](05_quantization.md) | Weight-only vs weight+activation vs KV-cache quantization; why the decode win is bandwidth not FLOPs; the INT4 large-batch reversal; quality evaluation that actually catches regressions |
| **[6. Attention Kernels](06_attention_kernels.md)** | [`06_attention_kernels.md`](06_attention_kernels.md) | Online softmax derived with the numerical-stability argument; FlashAttention's IO complexity; why it is not a FLOP reduction; how PagedAttention differs in purpose; decode-phase kernel variants |
| **[7. Parallelism](07_parallelism.md)** | [`07_parallelism.md`](07_parallelism.md) | TP vs PP vs EP; collective volume computed per decode step; why TP is the latency default and where it stops scaling; the single-host boundary and what breaks past it |
| **[8. Speculative Decoding](08_speculative_decoding.md)** | [`08_speculative_decoding.md`](08_speculative_decoding.md) | Acceptance-rate math; expected tokens per verify step; why it works only because decode wastes FLOPs; the exact batch size at which it stops paying |
| **[9. Confidential Computing](09_confidential_computing.md)** | [`09_confidential_computing.md`](09_confidential_computing.md) | Where CC cost lands: memory encryption, bounce buffers, attestation; why steady-state decode is nearly unaffected and model load is not; a stress-test of my CPU-pinning null result, including where the hypothesis is incomplete |
| **[10. Disaggregation](10_disaggregated_serving.md)** | [`10_disaggregated_serving.md`](10_disaggregated_serving.md) | Why splitting the phases follows from Note 1; KV transfer cost computed; layer-wise overlap; the P:D ratio; when chunked prefill is the better answer |
| **[11. Cost Modeling](11_cost_modeling.md)** | [`11_cost_modeling.md`](11_cost_modeling.md) | Cost per million tokens as a function of utilization, batch, quantization and accelerator; a worked model for 8B and 70B; which lever to pull when the mandate is "reduce serving cost" |
| **[12. Hands-On Lab](12_hands_on_lab.md)** | [`12_hands_on_lab.md`](12_hands_on_lab.md) | A runnable single-GPU procedure that reproduces the curves in Notes 1–3, with commands, and result tables to fill in |
| **[Appendix A: Numbers](appendix_numbers.md)** | [`appendix_numbers.md`](appendix_numbers.md) | The hardware, model and formula constants worth memorizing, on one page |
| **[Appendix B: Checklist](appendix_interview_checklist.md)** | [`appendix_interview_checklist.md`](appendix_interview_checklist.md) | The readiness checklist, with a model answer sketch for each item |
| **[Appendix C: Reading List](appendix_reading_list.md)** | [`appendix_reading_list.md`](appendix_reading_list.md) | Annotated primary sources — papers and source files, ordered by usefulness |

---

## Part 4: How to Read These Notes

Each note is built the same way, deliberately:

1. **The arithmetic first.** A formula derived from something physical — bytes moved, FLOPs
   performed — before any mechanism is named.
2. **A worked example on a real model.** Llama 3 8B and Llama 3 70B appear throughout so that the
   numbers accumulate into intuition rather than resetting each time.
3. **The implementation.** A named file and symbol in vLLM or SGLang, so the mechanism can be read
   rather than believed.
4. **The trade-off.** What the optimization costs, and the regime in which it reverses.
5. **A "Common follow-up questions" appendix.** Five to eight interview-shaped questions with
   written answers, at the end of every note.

Each note also carries a **"Say this out loud"** box: the two- or three-sentence version of its
central argument, which is the form the answer actually needs to take under questioning.

Start with [Note 1](01_prefill_vs_decode.md). Everything else hangs off it.
