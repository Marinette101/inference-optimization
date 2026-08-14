# Appendix B: Interview Readiness Checklist

Each item is one of the eight capabilities the note series was built to deliver, with a **model
answer sketch** — the shape of a good spoken answer, roughly 60–90 seconds each. The sketches are
deliberately compressed; if any of them reads as unfamiliar, that is a pointer back to a note.

The test for every item: *does this give me the reasoning chain, or just the vocabulary?*

---

## ☐ 1. Explain why prefill and decode are bound by different resources, with numbers

> Arithmetic intensity is FLOPs per byte moved. For a transformer's weight matrices, a forward pass
> over $N$ tokens does $2PN$ FLOPs against $Pw$ bytes of weight traffic, so intensity is $2N/w$ —
> **the parameter count cancels, and in bf16 it is just the token count**. Prefill puts thousands of
> tokens in a pass; decode puts one per sequence, so intensity equals the batch size. An H100 does
> 989 TFLOP/s against 3.35 TB/s, a ridge point of 295 FLOP/byte. Prefill at 2,048 tokens sits far
> above it and saturates the tensor cores; decode at batch 32 sits at 32 and uses about 11% of the
> chip's arithmetic. So prefill is compute-bound and sets TTFT, decode is bandwidth-bound and sets
> ITL — and the ~89% of idle FLOPs is exactly the budget speculative decoding spends.

**Follow-ups to expect:** does the parameter count matter? (No — it cancels.) Does FP8 move the
crossover? (No, for W8A8: bytes halve but the ridge point doubles.) → [Note 1](01_prefill_vs_decode.md)

---

## ☐ 2. Compute a KV cache size and the resulting max concurrency

> KV per token is $2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}}
> \times$ bytes — the KV head count, not the query head count, which is the whole point of GQA. For
> Llama 3 70B: $2 \times 80 \times 8 \times 128 \times 2 = 320$ KiB per token. Budget is
> $0.9 \times \text{HBM} - \text{weights} - \text{reserve}$; on 8×H100 that is
> $576 - 141 - 12 \approx 423$ GB. At 8K context each sequence needs 2.68 GB, so about **157
> concurrent sequences**. Then I check the other two ceilings — `max_num_seqs`, and the batch at
> which ITL breaches the SLO — because the binding constraint is the smallest of the three, and
> naming which one binds is the actual answer.

**Follow-ups:** why KV and not weights? (Weights are fixed; KV scales with concurrency × context.)
What if TP > $n_{\text{kv heads}}$? (KV heads get replicated; per-GPU KV stops shrinking.)
→ [Note 3](03_kv_cache.md)

---

## ☐ 3. Explain what larger batch does to TTFT, ITL and throughput, and why they move differently

> Batching amortizes the weight read: the same 16 GB is read once no matter how wide the batch, so
> throughput rises nearly linearly at first. But each sequence has a private KV cache, so KV traffic
> grows with batch, and ITL rises with it. On an 8B model at 2K context, going from batch 1 to 128
> multiplies throughput by about 47 while multiplying ITL by only about 5. It stops being free at
> the crossover $BS = Pw/\text{KV}_{\text{tok}}$ — around batch 60 at 2K, batch 15 at 8K — where the
> KV term overtakes the weight term. TTFT is different again: it is flat until the server saturates,
> then it absorbs all further load while ITL stays roughly constant, because the scheduler serves
> running requests before waiting ones.

**Follow-ups:** why not batch 1024? (KV capacity, then ITL SLO, then diminishing returns.) What caps
it in practice? (KV budget, usually, not the scheduler.) → [Note 2](02_batching.md)

---

## ☐ 4. Given "TTFT is too high," produce three candidate causes and the distinguishing measurement

> First I split the latency into queue, prefill and decode time, because under load TTFT is a
> queueing metric before it is a compute one. Three candidates. **Saturation**: `num_requests_waiting`
> persistently positive while throughput is flat — fix with capacity or admission control.
> **KV thrashing**: `num_preemptions_total` rising with cache usage near 100%, and TTFT shows a cliff
> rather than a ramp — fix with FP8 KV, lower `max_num_seqs`, or more memory. **Prefill cost itself**:
> `request_prefill_time` dominates `request_queue_time`, with long prompts — check the prefix-cache
> hit rate first, then whether prompts exceed $P/(n_L d)$ where attention turns quadratic. The one
> split that separates them is queue-versus-prefill time; the counter that separates the first two is
> preemptions.

**Follow-ups:** what if it is only the first requests after deploy? (Cold start — weight loading and
CUDA graph capture.) → [Note 4](04_diagnostic_playbook.md)

---

## ☐ 5. Explain what quantization buys in decode and why it is not primarily about FLOPs

> Decode reads every weight to produce one token per sequence, so step time is bytes over bandwidth
> and the FLOPs are about 11% utilized at batch 32. Halving the weight bytes nearly halves the step;
> halving the FLOPs would change nothing. So weight-only INT4 gives about 3.8× at batch 1 — but only
> 1.3× at batch 128, because it shrinks the fixed weight term while the KV term, which grows with
> batch, is untouched. The right pairing is weight quantization *plus* FP8 KV cache. FP8 W8A8 is
> different in kind: Hopper executes FP8 natively at 2× the bf16 rate, so it halves bytes *and*
> doubles FLOPs, which is why it helps prefill too. Weight-only INT4 does the opposite to prefill —
> dequantized to fp16 inside the kernel — so on a loaded server where most steps contain prefill
> tokens, it is often a throughput regression.

**Follow-ups:** when does INT4 lose? (Compute-bound steps, i.e. steps containing prefill.) Why is KV
quantization more delicate? (Errors accumulate; keys pass through softmax.) → [Note 5](05_quantization.md)

---

## ☐ 6. Explain online softmax and why FlashAttention is IO-bound thinking

> Softmax needs the row max for stability and the row sum for normalization, which naively takes
> three passes. Online softmax keeps a running max and sum and, when a new tile raises the max,
> rescales everything accumulated so far by $e^{m_{\text{old}} - m_{\text{new}}}$ — one streaming
> pass, and **exact, not approximate**. The stability argument matters: fp16 overflows at $e^{11.1}$
> and real attention logits reach 20–50, so without subtracting the max you get `inf`, then `NaN`.
> Subtracting it makes every exponent $\leq 0$, so overflow is structurally impossible. That lets
> FlashAttention tile the computation and keep the $N \times N$ score matrix in SRAM instead of HBM.
> **FLOPs are unchanged — more in the backward pass** — only traffic falls, by about $d^2/M$. It is
> IO-bound thinking because attention's intensity is ~20 against a ridge point of 295. And because
> the merge is associative, attention becomes a reduction, which is what makes FlashDecoding's KV
> splitting and cascade attention possible.

**Follow-ups:** FlashAttention vs PagedAttention? (Orthogonal: how it is computed vs how KV is
stored.) → [Note 6](06_attention_kernels.md)

---

## ☐ 7. Explain when a model needs multi-host serving and what breaks at that boundary

> When weights plus a workable KV budget exceed one host's aggregate HBM — about 640 GB for 8×H100,
> so a 405B model in bf16 at ~810 GB is over, while a 70B at 141 GB is nowhere near. What breaks is
> tensor parallelism. TP does two all-reduces per layer, 160 per decode step for an 80-layer model,
> each carrying only ~512 KB — so decode collectives are **latency-bound, not bandwidth-bound**,
> about 1 ms per step on NVLink. Across hosts, latency goes from ~5 µs to ~25–50 µs, and multiplied
> by 160 that dominates: TP=16 across two hosts is measurably slower than TP=8 on one. So you change
> dimension — TP inside a host, pipeline parallelism across — because PP does one point-to-point
> hand-off per stage instead of 160 collectives. The cost is that PP does not divide per-token
> latency, only memory. And the orchestration requirement becomes a gang of pods that start together
> with rank known before process start, which is what LeaderWorkerSet provides.

**Follow-ups:** why not PP inside a host? (TP divides latency, PP does not, plus the bubble.)
→ [Note 7](07_parallelism.md)

---

## ☐ 8. Explain where confidential computing overhead lands — and defend the CPU pinning null result

> CC taxes exactly one path: host-to-device transfer, where bounce buffers and AES-GCM sit between
> guest memory and the GPU. Compute inside the GPU is unaffected, because HBM is protected by
> isolation rather than per-access encryption — so all the roofline reasoning still holds. In steady
> decode, host↔device traffic is a few hundred bytes per step, about 100 KB/s, while the 16 GB weight
> read and the KV traffic never leave HBM. That is five orders of magnitude off the encrypted path.
> The one large transfer is loading the weights, and that is where CC shows up — seconds to tens of
> seconds. So my CPU-pinning null result is consistent with the mechanism: per-request host work is
> tiny, so NUMA locality never reaches the critical path. **But I would not claim causation without
> two checks I did not run**: that pinning actually took effect on physical cores inside the CVM,
> since the guest only pins virtual CPUs; and a positive control showing pinning helps a
> NUMA-sensitive workload on the same machines. Without those, "no effect" and "the knob was broken"
> are indistinguishable.

**Follow-ups:** where would pinning matter? (CPU KV offload, model loading, co-tenanted nodes.)
What is CC's real cost? (Utilization, via cold starts — not throughput.)
→ [Note 9](09_confidential_computing.md), [Note 11](11_cost_modeling.md)

---

## Drills

Timed, from memory, no notes. If a drill takes more than 90 seconds, reread the note it points to.

| # | Drill | Note |
| ---: | :--- | :--- |
| 1 | Compute KV/token for Llama 3 70B, then $B_{\max}$ on 8×H100 at 8K | [3](03_kv_cache.md) |
| 2 | Compute the decode ITL floor for an 8B on one H100 at batch 32, 2K context | [1](01_prefill_vs_decode.md) |
| 3 | State the H100 ridge point and what fraction of FLOPs decode uses at batch 32 | [1](01_prefill_vs_decode.md) |
| 4 | Given $\alpha = 0.8$, $k = 4$, $c = 0.05$, compute the speculative speedup and its ceiling | [8](08_speculative_decoding.md) |
| 5 | Name the four monitoring signatures and the counter that separates each pair | [4](04_diagnostic_playbook.md) |
| 6 | Explain why TP=16 across hosts is slower than TP=8 on one, with the collective arithmetic | [7](07_parallelism.md) |
| 7 | Derive cost per 1M output tokens for a 70B on 8×H100, bf16 and FP8 | [11](11_cost_modeling.md) |
| 8 | Explain the online-softmax rescaling factor and why fp16 forces it | [6](06_attention_kernels.md) |
| 9 | Compute the P:D ratio for chat traffic and for summarization traffic | [10](10_disaggregated_serving.md) |
| 10 | Given "throughput plateaued," name three causes and the counter that distinguishes them | [4](04_diagnostic_playbook.md) |

## Three Things to Avoid Saying

| Don't say | Say instead |
| :--- | :--- |
| "Decode is memory-bound" *and stop there* | "...arithmetic intensity equals batch size, against a ridge point of 295, so about 11% of the FLOPs at batch 32" |
| "Quantization makes it faster" | "Which tensor, which resource it frees, and in which batch regime — because weight-only INT4 is a regression on prefill-heavy steps" |
| "GPU utilization was 100%" | "`nvidia-smi` utilization is not a saturation signal; MBU was X%, and `num_requests_waiting` was Y" |
