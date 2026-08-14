# Note 6: Attention Kernels — FlashAttention and Online Softmax

FlashAttention is routinely described as "a faster attention algorithm," which gets the mechanism
exactly backwards. It performs **the same number of floating-point operations** as standard
attention — slightly more, in the backward pass — and it is faster anyway. The speedup comes
entirely from **not writing a large intermediate matrix to HBM**, which is the same
memory-versus-compute logic that runs through every other note here, applied one level down at the
kernel.

This note derives **online softmax** properly, including the numerical-stability argument, works a
numeric example of the merge, computes **FlashAttention's IO complexity**, explains what
**FlashAttention-2 and -3** changed and why, covers the **decode-phase variant**, and separates
FlashAttention from **PagedAttention**, which solves a different problem entirely.

!!! info "Provenance"
    Algorithm from Dao et al., *FlashAttention* (NeurIPS 2022), *FlashAttention-2* (2023) and
    *FlashAttention-3* (2024); online softmax from Milakov & Gimelshein (2018). SRAM sizes and
    throughput ratios are per-architecture and cited inline.

---

## Part 1: The Problem

### 1.1 Standard Attention Materializes an $S \times S$ Matrix

The textbook implementation, per head:

```python
S = Q @ K.T / sqrt(d)      # (N, N)  ← written to HBM
P = softmax(S, dim=-1)     # (N, N)  ← read from HBM, written to HBM
O = P @ V                  # (N, d)  ← P read from HBM again
```

The two GEMMs are tensor-core work. Everything between them is memory traffic on an $N \times N$
matrix. At $N = 8192$ in fp16, that matrix is 134 MB **per head per layer** — and it is written,
read, written, and read again.

| Cost | At $N = 8192$, $d = 128$, 32 heads, per layer |
| :--- | ---: |
| Useful FLOPs | $4 N^2 d \approx 3.4 \times 10^{11}$ |
| HBM traffic (standard) | ~4 × 134 MB × 32 heads ≈ **17 GB** |
| Arithmetic intensity | $3.4 \times 10^{11} / 1.7 \times 10^{10} \approx 20$ **FLOP/byte** |

**Intensity 20, against a ridge point of 295.** Standard attention is memory-bound by a factor of
15, and the FLOPs it performs are not the reason it is slow.

### 1.2 The Memory Cost Is Also Prohibitive

Beyond speed, the $O(N^2)$ intermediate has to *fit*. At $N = 8192$ across 32 heads, one layer's
score matrix is **4.3 GB** of activation memory. This is why long-context training and inference
were infeasible before 2022 — not because the arithmetic was too expensive, but because the
intermediate did not fit. FlashAttention reduces attention's activation memory to $O(N)$, and that
change is arguably more consequential than the speedup.

---

## Part 2: Online Softmax

Tiling attention requires computing softmax over a row *before having seen the whole row*, since
the row is processed one key-block at a time. Softmax appears to forbid this: the denominator is a
sum over all elements, and the max used for stability is a max over all elements. Online softmax is
the trick that makes it possible.

### 2.1 Why the Max Is There At All

The mathematically-plain softmax is

$$
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

and it is unusable in floating point. In fp16 the largest representable value is 65,504, so
$e^{x}$ overflows for $x > \ln(65504) \approx 11.09$. Attention logits in trained models routinely
reach 20–50, and in fp32 the limit is only $x > 88$. **Overflow produces `inf`, `inf/inf` produces
`NaN`, and the model output is destroyed** — not degraded, destroyed.

The safe form subtracts the row maximum:

$$
\text{softmax}(x)_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \qquad m = \max_j x_j
$$

Mathematically identical — the factor $e^{-m}$ cancels — but now every exponent argument is
$\leq 0$, so every $e^{x_i - m} \in (0, 1]$. **Overflow becomes structurally impossible.** Underflow
can occur for very negative arguments, but a term that underflows to zero was contributing
essentially nothing anyway, so it is benign. This asymmetry — overflow catastrophic, underflow
harmless — is the whole justification for subtracting the max rather than, say, dividing by a norm.

The cost is that the safe form needs **three passes** over the row: one for the max, one for the
sum, one to normalize. Three passes over an $N \times N$ matrix in HBM is exactly what we are
trying to avoid.

### 2.2 The Single-Pass Recurrence

Maintain a running max $m$ and a running sum $\ell$, and correct $\ell$ whenever the max moves.
Processing block $t$ with local max $m^{(t)}$ and local sum $\ell^{(t)}$:

$$
m_{\text{new}} = \max(m_{\text{old}},\, m^{(t)})
$$
$$
\ell_{\text{new}} = e^{\,m_{\text{old}} - m_{\text{new}}}\,\ell_{\text{old}} \;+\; e^{\,m^{(t)} - m_{\text{new}}}\,\ell^{(t)}
$$

The factor $e^{m_{\text{old}} - m_{\text{new}}}$ retroactively rebases everything accumulated so far
onto the new maximum. Both correction factors are $\leq 1$ by construction, so the recurrence never
amplifies — the stability guarantee survives the reformulation intact.

FlashAttention's contribution is extending the same rescaling to the **output accumulator**, so the
$P V$ product can also be accumulated incrementally:

$$
O_{\text{new}} = e^{\,m_{\text{old}} - m_{\text{new}}}\, O_{\text{old}} \;+\; e^{\,m^{(t)} - m_{\text{new}}}\, P^{(t)} V^{(t)}
$$

with the division by $\ell$ deferred to the very end. **Now attention is a single streaming pass
that never materializes the score matrix**, and requires only $O(B_r \times d)$ of accumulator state.

### 2.3 A Worked Merge

Take four logits $x = [1, 3, 2, 8]$ in two tiles.

| | Tile A $= [1, 3]$ | Tile B $= [2, 8]$ |
| :--- | ---: | ---: |
| local max $m$ | 3 | 8 |
| local $\ell$ | $e^{-2} + e^{0} = 1.1353$ | $e^{-6} + e^{0} = 1.00248$ |

Merge:

$$
m = \max(3, 8) = 8
$$
$$
\ell = e^{3-8}(1.1353) + e^{8-8}(1.00248) = 0.006738 \times 1.1353 + 1.00248 = 1.010129
$$

Direct computation as a check: $m = 8$, $\ell = e^{-7} + e^{-5} + e^{-6} + e^{0} = 0.000912 +
0.006738 + 0.002479 + 1 = 1.010129$. **Exact agreement** — online softmax is not an approximation.
That is worth stating clearly, because people assume a streaming reformulation must trade accuracy,
and it does not.

### 2.4 The Property That Makes Everything Else Possible

The merge operator is **associative**: combining $(m_1, \ell_1, O_1)$ with $(m_2, \ell_2, O_2)$
gives the same result in any grouping. Attention therefore becomes a *reduction*, and reductions
parallelize and compose freely. That single algebraic fact is reused three times in modern serving:

| Reuse | What is split | Why it matters |
| :--- | :--- | :--- |
| **FlashAttention** | Key blocks within one query tile | Never materialize $S \times S$ |
| **FlashDecoding / split-K** | The KV sequence, across SMs | Restores parallelism when query length is 1 (§5) |
| **Cascade / shared-prefix attention** | Shared prefix vs. private suffix | Read a shared prefix once per batch, not once per sequence ([Note 3 §4.3](03_kv_cache.md)) |

If you can only remember one thing from this note beyond the stability argument, make it this:
**online softmax turns attention into an associative reduction**, and every later attention
optimization is an exploitation of that.

---

## Part 3: Tiling and IO Complexity

### 3.1 The Loop Structure

```mermaid
flowchart TD
    subgraph HBM ["HBM · slow, large"]
        QK["Q, K, V (N × d each)"]
        OUT["O (N × d)"]
    end
    subgraph SRAM ["SRAM · ~228 KB/SM on H100 · ~100× faster"]
        QB["Q block (B_r × d)"]
        KB["K,V block (B_c × d)"]
        ACC["accumulators: O_i, m_i, ℓ_i"]
    end
    QK -->|"load once per outer iter"| QB
    QK -->|"load per inner iter"| KB
    QB --> ACC
    KB --> ACC
    ACC -->|"write once, after inner loop"| OUT
```

```
for each query block i:                 # outer loop, B_r rows of Q
    load Q_i into SRAM; init O_i, m_i, ℓ_i
    for each key block j:               # inner loop, B_c keys
        load K_j, V_j into SRAM
        S_ij = Q_i K_jᵀ / √d            # stays in SRAM — never touches HBM
        m_new = max(m_i, rowmax(S_ij))
        P_ij  = exp(S_ij − m_new)
        O_i   = O_i · exp(m_i − m_new) + P_ij V_j
        ℓ_i   = ℓ_i · exp(m_i − m_new) + rowsum(P_ij)
        m_i   = m_new
    write O_i / ℓ_i to HBM              # one write per query block
```

Block sizes are chosen so that $Q_i$, $K_j$, $V_j$ and the accumulators fit in SRAM. With
$B_r = B_c = 128$ and $d = 128$ in fp16, that is roughly $4 \times 128 \times 128 \times 2 = 131$ KB,
comfortably inside H100's 228 KB of shared memory per SM and tight on A100's 164 KB. **Occupancy is
what actually sets the block size**, which is why FlashAttention's tuned tile sizes differ per
architecture and per head dimension.

### 3.2 The IO Complexity Result

| | HBM accesses |
| :--- | :--- |
| Standard attention | $\Theta(N d + N^2)$ |
| FlashAttention | $\Theta(N^2 d^2 M^{-1})$, with $M$ = SRAM size in elements |

The ratio is $d^2 / M$. With $d = 128$ and $M \approx 10^5$ elements, that is $16384/10^5 \approx
0.16$ — roughly a **6× reduction in HBM traffic**, and it improves as SRAM grows. Measured wall-clock
speedups on the attention kernel are 2–4×, with the gap between 6× and 2–4× accounted for by the
kernel not being purely IO-limited once the traffic falls.

**FLOPs are unchanged.** The forward pass performs exactly the same $4N^2d$ operations; the backward
pass performs *more*, because it recomputes $S$ and $P$ from the stored $(m, \ell)$ statistics rather
than reading them back. FlashAttention trades extra arithmetic for less memory traffic — the correct
trade on hardware with a ridge point of 295, and the single sentence that best demonstrates you
understand what it is.

### 3.3 Why Non-Matmul FLOPs Are Expensive

An underappreciated detail that explains FlashAttention-2's design. On an A100, tensor-core matmul
runs at 312 TFLOP/s while non-matmul FP32 runs at 19.5 TFLOP/s — a **16× penalty**. Every `exp`,
every rescale, every rowmax is charged at that rate. A kernel that is 1% non-matmul FLOPs by count
can spend 14% of its time on them.

This is why FlashAttention-2's headline change was *moving the rescaling out of the inner loop*:
instead of rescaling $O_i$ on every key block, it accumulates unscaled and applies a single
correction at the end. Pure bookkeeping, and worth roughly 2×.

---

## Part 4: FlashAttention-2 and -3

| Version | Key changes | Achieved fraction of peak |
| :--- | :--- | :--- |
| **FA-1** (2022) | Tiling + online softmax; $O(N)$ memory | ~25–40% on A100 |
| **FA-2** (2023) | Fewer non-matmul FLOPs; parallelize over sequence length (not just batch × heads); better warp partitioning to cut shared-memory traffic | ~50–70% on A100 |
| **FA-3** (2024) | Hopper-specific: TMA async copies, warp specialization (producer/consumer), **overlap softmax with GEMM**, FP8 support | ~75% of H100 bf16 peak (~740 TFLOP/s) |

FA-3's central idea is worth being able to state, because it is a genuinely different kind of
optimization from the first two. **Softmax and GEMM execute on different hardware units** — the
exponentials run on the special-function units, the matmuls on the tensor cores. In FA-2 they
serialize: compute $S$, then softmax it, then multiply by $V$. FA-3 warp-specializes so that one
warp group runs softmax for block $j$ while another runs the GEMM for block $j+1$, hiding the
softmax latency behind tensor-core work. It is instruction-level pipelining applied across
functional units, and it is only possible because the online-softmax formulation made the blocks
independent.

The parallelization change in FA-2 matters more than it sounds for serving specifically: FA-1
parallelized over batch × heads only, which is plenty during training but leaves an inference server
at batch 4 running 4 × 32 = 128 blocks on a 132-SM H100. Adding sequence-length parallelism fixed
the long-sequence, small-batch case, which is exactly the prefill of a single long request.

---

## Part 5: The Decode Problem and FlashDecoding

Everything above optimizes a kernel with many query rows. **In decode there is exactly one query
row per sequence**, and the structure changes character:

| | Prefill attention | Decode attention |
| :--- | :--- | :--- |
| Query rows | $N$ (thousands) | 1 per sequence |
| Work shape | $N \times N$ scores | $1 \times S$ scores |
| Arithmetic intensity | ~20, memory-bound but rich in parallelism | **~1 (MHA) to ~8 (GQA)** |
| Parallelism available | batch × heads × query blocks | **batch × heads only** |
| Bottleneck | HBM traffic for scores | HBM traffic for the KV cache |

At batch 4 with 32 heads, that is 128 parallel blocks on a GPU with 132 SMs — roughly one block per
SM, with no room to hide memory latency. The GPU is idle waiting on KV reads.

**FlashDecoding** fixes this by splitting the KV sequence itself. Each split computes a partial
$(O, m, \ell)$ over its slice of the KV cache in parallel, and the partials are combined with
exactly the merge rule from §2.2 — this is the associativity property paying off. At batch 4, 32
heads and 8 KV splits, parallelism rises to 1,024 blocks and the SMs saturate.

The regime where it matters is precise and worth naming: **small batch, long context.** At large
batch, batch × heads already saturates the GPU and splitting adds only reduction overhead. This is
why engines dispatch different attention kernels per phase and per shape rather than using one
implementation, and why an attention backend selection can be a real performance variable.

---

## Part 6: FlashAttention vs PagedAttention

These are constantly conflated. They solve unrelated problems and are used together.

| | **FlashAttention** | **PagedAttention** |
| :--- | :--- | :--- |
| Problem solved | HBM traffic and $O(N^2)$ memory for the score matrix | Capacity wasted by contiguous KV preallocation |
| Resource optimized | Bandwidth and activation memory | **Capacity** |
| Mechanism | Tiling + online softmax; scores never leave SRAM | Block table indirection; KV stored non-contiguously |
| Primary win | 2–4× on the attention kernel; $O(N)$ memory | ~4× more concurrent sequences |
| Phase | Both; most valuable in prefill | Decode (it is about how KV is *stored*) |
| Composable? | **Yes** — production kernels are paged FlashAttention | Yes |

The one-line disambiguation: **FlashAttention changes how attention is *computed*; PagedAttention
changes how the KV cache is *stored*.** Modern vLLM runs FlashAttention-family kernels that accept a
block table, getting both. Being able to state that they are orthogonal, rather than competing
alternatives, is a small but reliable signal.

### Where This Lives

| Concern | Location | Symbol |
| :--- | :--- | :--- |
| vLLM attention backend | `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionImpl.forward`, `FlashAttentionMetadata` |
| Backend selection logic | `vllm/attention/selector.py` | `get_attn_backend` |
| Alternative backend | `vllm/v1/attention/backends/flashinfer.py` | `FlashInferImpl` |
| Reference kernel | `flash-attn` package | `flash_attn/flash_attn_interface.py`; CUDA in `csrc/` |
| Readable implementation | Triton tutorials | `06-fused-attention.py` — the best place to actually read the algorithm |

The Triton fused-attention tutorial is genuinely the fastest route to understanding: it is about 200
lines of Python-like code and the online-softmax recurrence is visible in the inner loop.

!!! quote "Say this out loud"
    FlashAttention performs the same FLOPs as standard attention — more in the backward pass — and
    is faster because it never writes the $N \times N$ score matrix to HBM. Standard attention has
    arithmetic intensity around 20 against a ridge point of 295, so it is memory-bound by an order
    of magnitude, and the fix is to move bytes rather than to reduce arithmetic. The enabler is
    online softmax: you keep a running max and running sum, and when a new tile raises the max you
    rescale everything accumulated so far by $e^{m_{\text{old}} - m_{\text{new}}}$. That is exact,
    not approximate, and it preserves the numerical-stability property that makes softmax usable at
    all — every exponent argument stays $\leq 0$, so overflow is structurally impossible, which
    matters because fp16 overflows at logit 11 and real attention logits reach 20–50. The deeper
    consequence is that the merge is associative, so attention becomes a reduction — and that is
    what makes FlashDecoding's KV splitting and cascade attention's shared-prefix reuse possible.

---

## Common Follow-Up Questions

**1. Explain online softmax and why FlashAttention is IO-bound thinking.**
Softmax needs the row max for numerical stability and the row sum for normalization, which naively
requires three passes over the row. Online softmax keeps a running max and sum and, whenever a new
block raises the max, rescales the accumulated sum and output by $e^{m_{\text{old}} -
m_{\text{new}}}$ — giving a single streaming pass with exact results. That lets FlashAttention tile
the computation and keep the score matrix in SRAM instead of HBM. The FLOPs are unchanged; only the
memory traffic falls, by roughly $d^2/M$. It is IO-bound thinking because the starting observation
is that attention's arithmetic intensity is ~20 against a ridge point of ~295 — it was never
compute-limited.

**2. Why subtract the maximum rather than some other normalization?**
Because the failure mode is asymmetric. Overflow gives `inf`, then `inf/inf` gives `NaN`, and the
output is destroyed; underflow gives zero for a term that was contributing nothing anyway.
Subtracting the max guarantees every exponent argument is $\leq 0$, making overflow structurally
impossible while accepting benign underflow. The margin is not comfortable: fp16 overflows at
logit ~11.1 and trained attention logits routinely reach 20–50.

**3. Does FlashAttention reduce FLOPs?**
No. The forward pass does exactly the same $4N^2d$ operations. The backward pass does *more*,
because it recomputes the scores and probabilities from the stored $(m, \ell)$ statistics rather
than reading a saved matrix. It trades additional arithmetic for reduced memory traffic, which is
the right trade on hardware whose ridge point is a few hundred FLOP/byte, and is the cleanest
example in these notes of the general principle that spare FLOPs are cheap.

**4. Why did FlashAttention-2 need to parallelize over sequence length?**
FA-1 parallelized only over batch × heads. In training with large batches, that saturates the GPU.
In inference — a single long prefill at batch 1, or a small-batch server — it does not: batch 1 with
32 heads gives 32 thread blocks on a 132-SM H100, leaving 75% of the machine idle. Adding
sequence-length parallelism fixes exactly the long-sequence, small-batch shape, which is the shape
inference actually has.

**5. What is different about attention during decode, and what fixes it?**
There is one query row per sequence instead of thousands, so parallelism collapses to batch × heads
and arithmetic intensity falls to ~1 for MHA (~8 for GQA-8). At small batch the GPU cannot fill
itself. FlashDecoding splits the KV sequence across SMs, computes partial $(O, m, \ell)$ for each
slice, and merges with the same online-softmax rule — which works only because that merge is
associative. It helps at small batch and long context, and adds pure overhead at large batch, so
engines select kernels per shape.

**6. FlashAttention and PagedAttention — competitors?**
No, orthogonal, and used together. FlashAttention changes how attention is *computed*: tiling plus
online softmax so the score matrix never reaches HBM, buying bandwidth and $O(N)$ activation memory.
PagedAttention changes how the KV cache is *stored*: block tables and non-contiguous allocation,
buying capacity and therefore concurrency. Production vLLM runs paged FlashAttention kernels and
gets both.

**7. Attention is 15% of my model's FLOPs but 40% of my prefill time. Why, and what do you do?**
Because attention's arithmetic intensity is far below the weight GEMMs'. The GEMMs run at intensity
equal to the token count — thousands, so compute-bound — while attention runs at ~20 and is
memory-bound, so it takes disproportionate time per FLOP. First check that a FlashAttention-family
kernel is actually being used rather than a naive fallback, which is a common misconfiguration and
worth several times the difference. Then check the head dimension and tile sizes against the
architecture, and consider FA-3 on Hopper. If the context is long enough that attention is genuinely
$O(S^2)$-dominant, the remaining answers are architectural: sliding-window or sparse attention.

**8. Would FlashAttention still be worth it on a hypothetical chip with infinite memory bandwidth?**
The speedup would vanish, since it buys only reduced HBM traffic. The $O(N)$ memory benefit would
remain and is arguably the more important half: standard attention needs $O(N^2)$ activation memory,
4.3 GB for one layer at 8K context across 32 heads, which is a capacity wall independent of
bandwidth. So on that chip you would still use it — to fit, not to go fast. That distinction between
the bandwidth win and the capacity win is the part most summaries omit.
