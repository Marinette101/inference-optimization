# Note 3: KV Cache — The Real Capacity Constraint

Ask "how many concurrent requests can this GPU serve?" and the answer is almost never about the
weights. Weights are a fixed, one-time cost. **The KV cache is the variable cost, it is paid per
sequence per token, and it is what actually runs out.** On an 80 GB H100 running an 8B model, the
weights take 20% of the memory and the KV cache takes essentially all of the rest — so every
capacity question, every concurrency ceiling, and most of the long-context story is KV arithmetic.

This note derives **the size formula**, applies it to **real models**, computes **max concurrency**
as an explicit procedure, explains **fragmentation and PagedAttention**, covers **prefix caching**,
puts numbers on **MQA / GQA / MLA / sliding window**, and closes by quantifying what the
**context-window axis of my own benchmark grid** was actually doing.

!!! info "Provenance"
    Model dimensions from published `config.json` files. Block-manager description follows vLLM
    **V1** (`vllm/v1/core/`), v0.9–v0.10 layout. Memory-budget arithmetic assumes vLLM's default
    `gpu_memory_utilization = 0.90`.

---

## Part 1: The Size Formula, Derived

### 1.1 Where the Bytes Come From

During decode, attention at layer $\ell$ needs the K and V vectors for **every previous position**.
Recomputing them would cost a full prefill per token, so they are cached. For one token at one
layer, the cache holds:

- one K vector of $n_{\text{kv heads}} \times d_{\text{head}}$ elements,
- one V vector of the same size.

Multiply through by layers, tokens, sequences and bytes per element:

$$
\boxed{\;\text{KV bytes} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv heads}} \cdot d_{\text{head}} \cdot b \cdot S \cdot B\;}
$$

The leading 2 is K-and-V; $b$ is bytes per element (2 for bf16/fp16, 1 for fp8). Everything except
$S$ and $B$ is a property of the architecture, so it is convenient to collapse it into a single
per-token constant:

$$
\text{KV}_{\text{tok}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv heads}} \cdot d_{\text{head}} \cdot b
$$

**This is the number to memorize per model.** Everything downstream — concurrency, ITL, cost per
token at long context — is $\text{KV}_{\text{tok}}$ multiplied by something.

!!! note "Two things the formula deliberately omits"
    It uses $n_{\text{kv heads}}$, not $n_{\text{heads}}$ — that distinction *is* GQA, and getting
    it wrong inflates Llama 3 70B's KV by 8×. And it does not depend on the hidden size $d$ except
    through $n_{\text{kv heads}} \times d_{\text{head}}$, which for GQA models is much smaller than
    $d$. For Llama 3 70B, $d = 8192$ but $n_{\text{kv}} \cdot d_{\text{head}} = 1024$.

### 1.2 Applied to Real Models

| Model | Layers | KV heads | $d_{\text{head}}$ | **$\text{KV}_{\text{tok}}$ (bf16)** | vs. MHA equivalent |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Llama 2 7B (MHA) | 32 | 32 | 128 | **512 KiB** | 1× (baseline) |
| Llama 3 8B (GQA-4) | 32 | 8 | 128 | **128 KiB** | 4× smaller |
| Llama 3 70B (GQA-8) | 80 | 8 | 128 | **320 KiB** | 8× smaller |
| Hypothetical 70B with MHA | 80 | 64 | 128 | 2,560 KiB | — |
| Mistral 7B (GQA-4, SWA 4096) | 32 | 8 | 128 | 128 KiB, **capped at 4,096 tokens** | 4× + capped |
| DeepSeek-V3 (MLA) | 61 | — | 512 + 64 latent | **~69 KiB** | ~57× smaller than its MHA equivalent |

The DeepSeek row is the one that reframes the subject. A **671B-parameter** model has a *smaller*
per-token KV cache than an 8B Llama. Architecture beats scale here by a wide margin, which is why
MLA is the single most consequential inference-oriented architecture change of recent years
([§5.3](#53-mla-compress-the-cache-not-the-heads)).

### 1.3 Per-Sequence, in Units You Can Feel

$\text{KV}_{\text{tok}} \times S$ for a single sequence:

| Context $S$ | Llama 3 8B | Llama 3 70B | DeepSeek-V3 (MLA) |
| ---: | ---: | ---: | ---: |
| 1,024 | 128 MiB | 320 MiB | 69 MiB |
| 4,096 | 512 MiB | 1.25 GiB | 275 MiB |
| 8,192 | **1.0 GiB** | **2.5 GiB** | 550 MiB |
| 32,768 | 4.0 GiB | 10 GiB | 2.2 GiB |
| 131,072 | 16 GiB | 40 GiB | 8.6 GiB |

**One Llama 3 70B request at 128K context needs 40 GiB of KV cache** — half of an H100's entire
memory, for a single user. That number, more than any other in these notes, explains why long
context is priced the way it is.

---

## Part 2: Computing Max Concurrency

### 2.1 The Memory Budget

vLLM's startup accounting, which is representative of every engine:

$$
\text{KV budget} = \underbrace{u \cdot M_{\text{HBM}}}_{\text{allowed}} - \underbrace{P \cdot w}_{\text{weights}} - \underbrace{R}_{\substack{\text{activations, CUDA graphs,}\\ \text{NCCL buffers, fragmentation}}}
$$

with $u$ = `--gpu-memory-utilization` (default 0.90) and $R$ typically 1–3 GB per GPU, larger with
CUDA graphs enabled and with high `max_num_batched_tokens`.

**Worked: Llama 3 8B on one 80 GB H100**

| Term | Value |
| :--- | ---: |
| HBM | 80.0 GB |
| × 0.90 utilization | 72.0 GB |
| − weights (bf16) | − 16.1 GB |
| − activations / graphs / NCCL | − ~1.5 GB |
| **= KV budget** | **≈ 54.4 GB** |

**Worked: Llama 3 70B on 8 × H100 (TP=8)**

| Term | Value |
| :--- | ---: |
| Aggregate HBM | 640 GB |
| × 0.90 | 576 GB |
| − weights | − 141.2 GB |
| − activations / graphs / NCCL (×8) | − ~12 GB |
| **= KV budget** | **≈ 423 GB** |

### 2.2 Max Concurrency

$$
B_{\max} = \left\lfloor \frac{\text{KV budget}}{\text{KV}_{\text{tok}} \times S} \right\rfloor
$$

| Context $S$ | **8B on 1×H100** (54.4 GB) | **70B on 8×H100** (423 GB) |
| ---: | ---: | ---: |
| 1,024 | 405 | 1,260 |
| 2,048 | 202 | 630 |
| 4,096 | 101 | 315 |
| 8,192 | **50** | **157** |
| 32,768 | 12 | 39 |
| 131,072 | **3** | **9** |

!!! tip "The four-step sizing procedure — do this out loud"
    Given "model X on hardware Y, how many concurrent requests at context Z?":
    **(1)** $\text{KV}_{\text{tok}} = 2 \cdot n_L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b$.
    **(2)** Budget $= 0.9 M_{\text{HBM}} - Pw - R$.
    **(3)** $B_{\max} = \text{budget} / (\text{KV}_{\text{tok}} \cdot Z)$.
    **(4)** Sanity-check against the *other* two ceilings: `max_num_seqs`, and the batch size at
    which ITL breaches your SLO (Note 2 §2.1). The binding constraint is the smallest of the three,
    and naming which one binds is the actual answer.

### 2.3 Which Ceiling Actually Binds?

Three ceilings compete, and the interesting deployments are the ones where the binding constraint
is not the obvious one:

| Scenario | KV ceiling | `max_num_seqs` | ITL SLO ceiling | Binds |
| :--- | ---: | ---: | ---: | :--- |
| 8B, 2K context, throughput job | 202 | 256 | — | **KV** |
| 8B, 2K context, 20 ms ITL SLO | 202 | 256 | ~110 | **SLO** |
| 8B, 128K context | 3 | 256 | ~50 | **KV, brutally** |
| 70B, 8K, 30 ms ITL SLO | 157 | 256 | ~90 | **SLO** |
| 8B, 512 context, default config | 811 | **256** | ~400 | **`max_num_seqs`** |

The last row is a real and common misconfiguration: on short-prompt traffic the engine leaves half
the GPU's capacity unused because a default sequence cap binds before memory does. It is the
cheapest performance win in the entire note and the first thing to check on a short-prompt
deployment.

---

## Part 3: Fragmentation and PagedAttention

### 3.1 The Problem Paged Memory Solves

Before vLLM, engines reserved a contiguous buffer of `max_model_len` tokens per sequence at
admission, because attention kernels required contiguous KV. The waste is threefold:

| Waste type | Cause | Magnitude for a 2K-token request under a 32K limit |
| :--- | :--- | ---: |
| **Internal fragmentation** | Reserved for the maximum, used for the actual | $1 - 2048/32768 =$ **94%** |
| **Reservation waste** | Slots reserved for tokens not yet generated | Included above |
| **External fragmentation** | Contiguous buffers of differing sizes leave unusable gaps | Additional, allocator-dependent |

The vLLM paper measured 60–80% of KV memory wasted in the systems of the day, and under 4% with
paging. Restating that in Part 2's terms: **paging roughly quadrupled achievable concurrency at no
hardware cost**, which is why it produced a step change rather than an incremental one.

### 3.2 The Mechanism

Borrowed wholesale from virtual memory:

```mermaid
flowchart LR
    subgraph LOGICAL ["Sequence A · logical blocks"]
        L0["blk 0<br>tok 0–15"] --> L1["blk 1<br>tok 16–31"] --> L2["blk 2<br>tok 32–47"]
    end
    subgraph TABLE ["Block table (per sequence)"]
        T["0 → 91<br>1 → 12<br>2 → 47"]
    end
    subgraph PHYSICAL ["HBM · physical block pool (non-contiguous)"]
        P12["phys 12"]
        P47["phys 47"]
        P91["phys 91"]
        PF["… free list …"]
    end
    LOGICAL --> TABLE
    TABLE --> PHYSICAL
```

- **Block size** is 16 tokens by default in vLLM. For Llama 3 8B one block is
  $16 \times 128\ \text{KiB} = 2$ MiB; a 54.4 GB budget is ~26,000 blocks.
- **Internal fragmentation is bounded by one block per sequence** — at most 15 wasted token slots,
  i.e. $\leq 2$ MiB, i.e. **under 0.8% at 2K context**. This is the whole win, stated numerically.
- **The attention kernel takes the block table as an argument** and gathers KV blocks by index
  instead of striding through contiguous memory. That is the "PagedAttention" kernel; the cost is a
  modest indirection overhead, historically ~5–15% versus a contiguous kernel, largely closed since
  by FlashAttention-family kernels with paged support.
- **Blocks are reference-counted**, which makes sharing free: parallel sampling, beam search and
  prefix caching are all "point two block tables at the same physical block," with copy-on-write on
  divergence.

### 3.3 Where It Lives in vLLM V1

| Concern | File | Symbol |
| :--- | :--- | :--- |
| Per-request allocation, block tables | `vllm/v1/core/kv_cache_manager.py` | `KVCacheManager.allocate_slots`, `get_computed_blocks` |
| The physical pool, free list, eviction | `vllm/v1/core/block_pool.py` | `BlockPool`, `FreeKVCacheBlockQueue` |
| Block hashing for prefix reuse | `vllm/v1/core/kv_cache_utils.py` | `hash_block_tokens`, `BlockHash` |
| Budget computation at startup | `vllm/v1/worker/gpu_worker.py` | `determine_available_memory` |
| Paged attention kernel entry | `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionImpl.forward` |

Reading `allocate_slots` next to Note 2's scheduler excerpt is the single most clarifying pairing in
these notes: it is the exact point where a capacity limit becomes a scheduling decision.

---

## Part 4: Prefix Caching

### 4.1 The Mechanism

If two requests share a prefix, they compute identical K and V for it. Prefix caching makes the
second request reuse the first's blocks instead of recomputing them.

The identity of a block is a hash chain, so that a block means "these tokens, in this position,
after exactly this history":

$$
h_i = \text{hash}(h_{i-1},\; \text{token ids in block } i,\; \text{extra keys})
$$

`extra_keys` covers LoRA adapter id, multimodal inputs, cache salt — anything that changes the KV
for identical token ids. Blocks are inserted into a hash table on completion, reference-counted
while in use, and evicted **LRU** from the free queue when the pool is exhausted. Eviction is only
of *unreferenced* blocks, so caching never causes preemption.

### 4.2 What It Buys, Quantified

Prefix caching removes prefill work, and only prefill work:

| Workload | Shared prefix | Total prompt | TTFT reduction | ITL change |
| :--- | ---: | ---: | ---: | :--- |
| System prompt + short query | 800 | 1,000 | ~80% | none |
| Few-shot classification | 3,000 | 3,200 | ~94% | none |
| Multi-turn chat, turn 5 | 4,000 | 4,300 | ~93% | none |
| RAG with unique documents | ~0 | 8,000 | ~0% | none |
| Long doc + many questions | 30,000 | 30,100 | ~99.7% | none |

The last two rows are the ones to have ready. **Prefix caching is a traffic-shape optimization, not
a model optimization.** On multi-turn chat and agent workloads it is close to free money; on RAG
with distinct retrieved chunks per query it does nothing, and the fix there is a different one
(cache at the document level, or reorder the prompt so the shared part comes first — prefix caching
matches from position 0, so a shared *suffix* is worthless).

### 4.3 The Exception: When Sharing Does Help Decode

The "no ITL change" column has one important exception. If many sequences in a batch share a long
prefix, a **cascade / shared-prefix attention** kernel can read the shared KV blocks *once* for the
whole batch instead of once per sequence, then combine with each sequence's private suffix using
the online-softmax merge from [Note 6](06_attention_kernels.md). That converts the shared portion of
KV traffic from $O(B \cdot S_{\text{shared}})$ to $O(S_{\text{shared}})$ — a genuine decode
bandwidth win, and the only mechanism in these notes that lets batching amortize KV traffic at all.
It shows up in vLLM and SGLang as cascade attention / shared-prefix kernels, and is worth knowing
about precisely because it is the exception to Principle 2.

---

## Part 5: Architectural KV Reduction

### 5.1 MQA and GQA

Multi-head attention gives every query head its own K and V. **Multi-query attention** (MQA) gives
all heads a single shared KV head. **Grouped-query attention** (GQA) interpolates: $n_{\text{kv}}$
groups, each serving $G = n_q / n_{\text{kv}}$ query heads.

| | KV reduction vs. MHA | Decode attention intensity | Quality cost |
| :--- | ---: | ---: | :--- |
| MHA | 1× | 1 FLOP/byte | baseline |
| GQA-4 (Llama 3 8B) | 4× | 4 | Small; recovered with ~5% of pretraining compute of uptraining |
| GQA-8 (Llama 3 70B) | 8× | 8 | Small |
| MQA | $n_q$× (32–64×) | 32–64 | Measurable degradation and training instability at scale — the reason GQA won |

**GQA is doing two jobs at once, and most explanations mention only the first.** It reduces the KV
*bytes* (capacity → more concurrency) and it raises decode attention's *arithmetic intensity*
(bandwidth → faster steps), because $G$ query heads now share one KV read. Saying both is the
difference between describing the feature and explaining it.

### 5.2 Sliding-Window and Hybrid Attention

Mistral's sliding-window attention, and the local/global interleaving used in Gemma-family models,
cap how far back a layer may attend. The consequence for the cache is categorical rather than
proportional:

$$
\text{KV bytes per sequence} = \text{KV}_{\text{tok}} \times \min(S,\, W)
$$

**Per-sequence KV becomes constant beyond the window.** A 4,096-token window means a 128K-context
request costs the same KV as a 4K one — a 32× reduction — at the cost of the model being unable to
attend directly past the window in those layers. Hybrid designs interleave a few global layers with
many local ones to keep long-range capability while making the *average* per-token KV small, which
is why they are attractive for long-context serving specifically.

### 5.3 MLA: Compress the Cache, Not the Heads

Multi-head latent attention (DeepSeek-V2/V3) caches a single low-rank latent $c^{KV}$ per token
plus a small decoupled RoPE component, and reconstructs per-head K and V by projection at use time:

$$
\text{KV}_{\text{tok}}^{\text{MLA}} = n_{\text{layers}} \cdot (d_{\text{latent}} + d_{\text{rope}}) \cdot b
$$

For DeepSeek-V3: $61 \times (512 + 64) \times 2 = 70{,}272$ bytes $\approx 69$ KiB/token, against
roughly 3.8 MiB/token for the MHA-equivalent shape — about **57×**.

Note the structural difference from GQA: there is no leading factor of 2, because a single latent
replaces both K and V. And the second-order effect matters as much as the first: the projections
that reconstruct K and V per head are extra FLOPs performed against a much smaller read, so
**MLA raises decode attention's arithmetic intensity by roughly two orders of magnitude**, moving
it from ~1 FLOP/byte toward the ridge point. MLA spends the FLOPs that Note 1 showed were idle
anyway. That is the argument, and it is a considerably better one than "it saves memory."

### 5.4 KV Quantization: The Serving-Time Lever

The architectural options above are chosen at pretraining time. The one you control at deployment
is the cache dtype:

| KV dtype | Bytes/element | 8B KV/token | Concurrency at 8K | Decode KV traffic |
| :--- | ---: | ---: | ---: | ---: |
| bf16/fp16 | 2 | 128 KiB | 50 | 1× |
| **fp8 (e4m3)** | 1 | 64 KiB | **101** | 0.5× |
| int4 (grouped) | 0.5 + scales | ~36 KiB | ~180 | ~0.28× |

FP8 KV cache is close to a free doubling of concurrency on Hopper and later, where the conversion
is hardware-supported. Its cost is accuracy, concentrated exactly where you least want it — long
context, retrieval-style tasks — because errors in old cached keys accumulate over many attention
computations. [Note 5](05_quantization.md) covers how to evaluate that properly.

---

## Part 6: What the Context-Window Axis of My Benchmark Actually Did

My three serving configurations differed in batch size and context window. Part 2 makes the
context-window axis quantifiable — with one large caveat that has to come first.

### 6.1 The Caveat: Configured Context Is Not Consumed Context

In vLLM-family engines, the KV pool is sized from `gpu_memory_utilization` at startup and is
**independent of `max_model_len`**. So raising the configured context window does not shrink the
pool, and lowering it does not grow it. What the configured window changes is:

1. the maximum a *single* request may consume,
2. whether long requests are admitted at all,
3. some profiling and CUDA-graph capture heuristics.

**Actual KV consumption is driven by the prompt and output lengths in the traffic, not by the
config.** If all three of my configurations were driven with the same prompt distribution, the
context-window axis moved nothing in steady state — which would be a sufficient explanation for a
flat result on that axis, entirely separate from the CPU-pinning question.

### 6.2 If Prompt Length Had Scaled With the Configured Window

Then the effect is large and precisely predictable — concurrency scales as $1/S$:

| Configured / used context | $B_{\max}$ (8B-class, ~54 GB budget) | Relative throughput | Relative cost/token |
| ---: | ---: | ---: | ---: |
| 2,048 | 202 | 1.00× | 1.00× |
| 8,192 | 50 | ~0.25× | ~4.0× |
| 32,768 | 12 | ~0.06× | ~17× |

At the ceiling, throughput falls exactly as $1/S$: the KV budget is fully consumed either way, so
step time is constant and only the sequence count changes. Cost per token rises correspondingly
([Note 11](11_cost_modeling.md)).

### 6.3 The Measurement That Would Have Settled It

One counter distinguishes every hypothesis above: **KV cache utilization**
(`vllm:gpu_cache_usage_perc` or equivalent), plus the preemption counter.

- Cache usage plateauing near 100% with rising preemptions → KV-bound; the context axis is real and
  binding.
- Cache usage sitting at 30% across all three configs → the context axis never engaged, and the
  binding constraint was `max_num_seqs` or offered load.

That single time series, logged alongside TTFT and ITL, converts an ambiguous grid into an
attributable one. It is the first thing I would add to the harness.

!!! quote "Say this out loud"
    KV cache is $2 \cdot n_{\text{layers}} \cdot n_{\text{kv heads}} \cdot d_{\text{head}}$ bytes per
    token per sequence — 128 KiB for Llama 3 8B, 320 KiB for 70B. On an 80 GB H100 running the 8B,
    weights take 16 GB and the remaining ~54 GB of KV budget buys 202 concurrent sequences at 2K
    context but only 3 at 128K, because concurrency scales as $1/S$. That is why KV, not weights,
    caps concurrency, and why PagedAttention mattered: reserving `max_model_len` per sequence wasted
    60–80% of the cache, while 16-token blocks bound waste to under one block per sequence. GQA and
    MLA attack the same constant from the architecture side, and MLA in particular raises decode
    attention's arithmetic intensity by two orders of magnitude, so it is a bandwidth optimization
    as much as a capacity one.

---

## Common Follow-Up Questions

**1. Compute the max batch size for Llama 3 70B on 8×H100 at 8K context.**
$\text{KV}_{\text{tok}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ B = 320 KiB. Budget
$= 640 \times 0.9 - 141.2 - 12 \approx 423$ GB. Per sequence at 8K: $320\ \text{KiB} \times 8192 =
2.68$ GB. So $B_{\max} \approx 157$. Then check the other two ceilings — `max_num_seqs` (default
256, not binding) and the ITL SLO: at batch 157 the step reads $17.65 + 42$ GB per GPU... which
exceeds what a 30 ms SLO allows, so **the SLO binds at roughly batch 90, not memory**. Naming which
ceiling binds is the answer; the arithmetic is just how you get there.

**2. Why does KV cache cap concurrency rather than weights?**
Weights are paid once: 16.1 GB for an 8B model, 20% of an H100. KV is paid per sequence per token
and scales without bound with concurrency × context. At 2K context the 202nd sequence has consumed
54 GB of KV against that fixed 16 GB of weights. The only regime where weights dominate is a very
large model on minimal hardware — a 70B on 2×H100 leaves ~19 GB of KV budget, about 7 sequences at
8K — and that regime is exactly when you add tensor parallelism, which divides weights per GPU and
restores the KV budget.

**3. What is the actual overhead of PagedAttention versus a contiguous KV layout?**
The kernel pays an indirection: it reads a block table and gathers non-contiguous blocks, which
historically cost ~5–15% versus an ideal contiguous kernel and has narrowed since as
FlashAttention-family kernels gained native paged support. That is trivially repaid — recovering
60–80% of wasted memory multiplies achievable batch size, and throughput scales with batch far
faster than 15%. The trade is a small constant-factor kernel cost for a large capacity gain, which
is the right trade whenever memory is the binding constraint. It would be the wrong trade at batch
1, which is why it is a serving optimization and not a general one.

**4. Prefix caching gives us a 90% TTFT reduction in benchmarks but nothing in production. Why?**
Almost certainly cache hit rate. Benchmarks replay the same prompts; production has traffic
diversity, and the LRU pool is finite — with a 54 GB budget and 128 KiB/token, you can hold about
440K tokens of cached prefix, which is a few hundred conversations, not a few hundred thousand.
Check the hit-rate metric first. Second candidate: the shared content is not a *prefix*. Matching
starts at position 0, so a shared system prompt placed *after* per-user content is invisible to the
cache. Third: `extra_keys` divergence — different LoRA adapters or multimodal inputs produce
different hashes for identical token ids.

**5. When would you *not* enable prefix caching?**
When hit rate is near zero and memory is the binding constraint, because cached blocks occupy pool
space that could hold live sequences. In practice the eviction policy makes this nearly harmless —
unreferenced blocks are evicted on demand, so caching never causes preemption — which is why it is
on by default in vLLM V1. The more realistic reason to disable it is correctness-adjacent: in
multi-tenant deployments, a shared cache is a cross-request side channel unless keyed per tenant.
`cache_salt` exists for precisely that, and reaching for it unprompted is a good signal in a
security-adjacent conversation.

**6. Does FP8 KV cache double throughput?**
It doubles *concurrency* at fixed context, and it halves the KV term of the decode step. Whether
that doubles throughput depends on which term dominated. At 2K context and batch 32, KV is 8.6 GB
against 16.1 GB of weights, so halving KV cuts step time by ~21% — meaningful, not double. At 32K
context, where KV is several times the weight term, the win approaches 2× and the concurrency gain
compounds it. **FP8 KV is a long-context optimization**, and quoting a single speedup number without
naming the context length is the mistake to avoid.

**7. A 671B MLA model has a smaller KV cache than an 8B Llama. How is that possible, and what does
it cost?**
KV size depends on layers × KV-head-dimension × 2, not on parameter count — and MLA replaces
per-head K and V with one shared low-rank latent, so the factor of 2 disappears along with the head
multiplicity: 61 layers × 576 dims × 2 bytes ≈ 69 KiB/token. The cost is extra projection FLOPs to
reconstruct per-head K and V at use time, plus a much more complex attention kernel and a decoupled
RoPE path. Both costs land on compute, which decode has in surplus, so the trade is close to free
in the memory-bound regime — and it is why MLA raises decode attention intensity rather than merely
shrinking the cache.

**8. Your GPU reports 95% KV cache utilization. Good or bad?**
Ambiguous on its own, which is why it is a good question. High utilization with zero preemptions and
an empty wait queue means you are efficiently using the pool — good. High utilization *with* rising
`num_preemptions_total` means you are thrashing: requests are being evicted and recomputed, which
burns prefill FLOPs and produces TTFT cliffs. The distinguishing measurement is the preemption
counter, not the utilization gauge. If you are thrashing, the levers in order of cost are: FP8 KV
cache (free 2× capacity), lower `max_num_seqs` (trade throughput for stability), shorter
`max_model_len` on the *request* side, or more GPUs.
