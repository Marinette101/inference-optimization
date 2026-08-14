# Note 4: The Diagnostic Playbook

This is the synthesis note — the one to reread the morning of the interview. Notes 1–3 built the
causal model; this one turns it into a procedure for the question that actually gets asked:
*"metric X is bad on this deployment. What do you look at?"*

Every branch below has the same three parts, because a diagnosis without a confirming measurement
is a guess, and a fix without a stated trade-off is a rumour:

> **cause → the measurement that confirms it → the fix and what it costs**

---

## Part 0: Before Touching Anything, Compute Three Numbers

Diagnosis is comparing observed against predicted. Without a prediction there is nothing to compare
against, and you end up trying knobs. Ninety seconds with the model card gives you all three:

| # | Number | Formula | Llama 3 8B on 1×H100 |
| :--- | :--- | :--- | ---: |
| 1 | **Weight bytes** | $P \times w$ | 16.1 GB |
| 2 | **KV per token** | $2 n_L n_{\text{kv}} d_h b$ | 128 KiB |
| 3 | **ITL floor** | $(Pw + B S \text{KV}_{\text{tok}}) / \beta$ | 7.4 ms at $B{=}32$, $S{=}2048$ |

Then the two derived quantities that every branch below refers to:

$$
\text{MBU} = \frac{P w + B \cdot S \cdot \text{KV}_{\text{tok}}}{T_{\text{step}} \cdot \beta}
\qquad
B_{\max} = \frac{u M_{\text{HBM}} - Pw - R}{\text{KV}_{\text{tok}} \cdot S}
$$

**Observed ITL ÷ predicted ITL floor is the single most informative ratio in serving diagnostics.**
A ratio near 1.3–1.6 (MBU 60–80%) means the memory system is the constraint and the only remaining
levers move bytes. A ratio of 3 means most of your step time is *not* reading weights, and
something fixable is eating it.

### The Measurement Inventory

| Layer | Signal | Source (vLLM naming) | What it tells you |
| :--- | :--- | :--- | :--- |
| **Latency split** | queue / prefill / decode time | `vllm:request_queue_time_seconds`, `..._prefill_time_seconds`, `..._decode_time_seconds` | Which phase owns the latency — **always look here first** |
| **Scheduler** | running / waiting counts | `vllm:num_requests_running`, `vllm:num_requests_waiting` | Saturated vs demand-limited |
| **Capacity** | KV utilization | `vllm:gpu_cache_usage_perc` | How close to the memory ceiling |
| **Thrash** | preemptions | `vllm:num_preemptions_total` | Past the ceiling — the unambiguous signal |
| **Work per step** | tokens per iteration | `vllm:iteration_tokens_total` | Whether the token budget binds |
| **Reuse** | prefix cache hit rate | `vllm:prefix_cache_hits_total / queries_total` | How much prefill you are avoiding |
| **Traffic shape** | prompt / generation length | `vllm:request_prompt_tokens`, `..._generation_tokens` | Which phase the traffic even stresses |
| **Hardware** | memory bandwidth active | DCGM `DCGM_FI_PROF_DRAM_ACTIVE` | The real MBU proxy |
| **Hardware** | tensor pipe active | DCGM `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` | Real compute utilization |
| **Hardware** | NVLink bytes | DCGM `DCGM_FI_PROF_NVLINK_*_BYTES` | Collective overhead from TP |

!!! danger "The metric that will mislead you"
    `nvidia-smi` "GPU-Util" reports whether *any* kernel was resident during the sampling interval.
    A decode loop at batch 1 and at batch 128 both read ~100%. It cannot distinguish saturated from
    idle-but-busy, and treating it as a utilization signal is the most common self-inflicted wound
    in this space. Use `DRAM_ACTIVE` and `PIPE_TENSOR_ACTIVE`.

---

## Part 1: TTFT Is Too High

```mermaid
flowchart TD
    A["TTFT too high"] --> B{"queue_time vs<br>prefill_time?"}
    B -->|"queue dominates"| C{"num_preemptions<br>rising?"}
    B -->|"prefill dominates"| D{"prompt length<br>distribution?"}
    B -->|"neither — gap unexplained"| E["Measured client-side<br>network / tokenizer / cold start"]

    C -->|yes| C1["<b>KV thrashing</b><br>fix: FP8 KV · ↓max_num_seqs · more HBM"]
    C -->|no| C2{"running &lt;<br>max_num_seqs?"}
    C2 -->|yes| C3["<b>Token-budget bound</b><br>fix: ↑max_num_batched_tokens"]
    C2 -->|no| C4["<b>Genuinely saturated</b><br>fix: capacity · admission control · shed load"]

    D -->|"long prompts"| D1{"S &gt; P/(n_L·d)?"}
    D1 -->|yes| D2["<b>Quadratic attention</b><br>fix: shorter context · disaggregate prefill"]
    D1 -->|no| D3{"prefix hit rate?"}
    D3 -->|low| D4["<b>Wasted prefill</b><br>fix: enable/repair prefix caching · reorder prompt"]
    D3 -->|high| D5{"chunk &lt; 512 tok?"}
    D5 -->|yes| D6["<b>Below the ridge point</b><br>fix: ↑max_num_batched_tokens"]
    D5 -->|no| D7["<b>At the compute floor</b><br>fix: more FLOPs · TP · FP8"]
```

| Cause | Confirming measurement | Fix | Cost of the fix |
| :--- | :--- | :--- | :--- |
| **Server saturated** | `num_requests_waiting` persistently > 0; throughput flat while TTFT climbs | Add replicas; admission control; shed load | Money, or rejected requests |
| **KV thrashing** | `num_preemptions_total` rising; `gpu_cache_usage_perc` ~100% | FP8 KV cache (2× capacity); lower `max_num_seqs`; larger GPU | Accuracy at long context; throughput |
| **Token budget too small** | `iteration_tokens_total` pinned at `max_num_batched_tokens` while `running < max_num_seqs` | Raise `--max-num-batched-tokens` | ITL spikes return (Note 2 §3.1) |
| **Long prompts, quadratic regime** | Prompt histogram p95 > $P/(n_L d)$ (≈61K for 8B) | Reduce context; disaggregate prefill; sparse/local attention | Quality or fleet complexity |
| **Prefix cache not hit** | `prefix_cache_hits / queries` low despite shared content | Enable caching; move shared content to the front; check `cache_salt`/LoRA divergence | Cross-tenant isolation must be handled |
| **Prefill chunks too small** | `max_num_batched_tokens` < 512 | Raise it above ~512 | ITL spikes |
| **Cold start only** | Only the first requests after deploy are slow | Pre-warm; CUDA graph capture at startup; faster weight loading | Startup time, not steady state — see [Note 9](09_confidential_computing.md) |
| **Measured client-side** | Server-side `request_prefill_time` is fine, client TTFT is not | Look at network, LB, tokenizer, streaming buffer | — |

!!! tip "The one-sentence version"
    **TTFT is a queueing metric before it is a compute metric.** Under load, `queue_time` usually
    dominates `prefill_time`, so the first split is always queue-vs-prefill, and the first two
    counters are `num_requests_waiting` and `num_preemptions_total`.

---

## Part 2: ITL / TPOT Is Too High

```mermaid
flowchart TD
    A["ITL too high"] --> B{"observed ITL ÷<br>predicted floor"}
    B -->|"1.0 – 1.6 · MBU 60–80%"| C["<b>At the bandwidth floor.</b><br>Only 3 levers exist"]
    B -->|"&gt; 2 · MBU &lt; 50%"| D{"p99 ≫ p50?"}

    C --> C1["1. Move fewer bytes<br>FP8 weights · FP8 KV · GQA/MLA model"]
    C --> C2["2. Buy more bandwidth<br>↑TP · H200/B200"]
    C --> C3["3. Carry fewer sequences<br>↓batch — costs throughput"]

    D -->|yes| D1["<b>Head-of-line blocking</b><br>fix: chunked prefill · ↓chunk size"]
    D -->|no| E{"num_requests_running?"}
    E -->|"at max"| F{"NVLink bytes high?"}
    E -->|"low"| E1["<b>Not a problem</b><br>small batch = low ITL by design"]
    F -->|yes| F1["<b>Collective overhead</b><br>fix: ↓TP · keep TP in one NVLink domain"]
    F -->|no| G{"CUDA graphs on?"}
    G -->|"no / eager"| G1["<b>Launch overhead</b><br>fix: disable enforce_eager"]
    G -->|yes| G2["<b>Sampling / logits overhead</b><br>fix: simplify sampling · check guided decoding, logprobs"]
```

| Cause | Confirming measurement | Fix | Cost of the fix |
| :--- | :--- | :--- | :--- |
| **At the bandwidth floor** | MBU 60–80%; observed ≈ 1.3× predicted | FP8 W8A8 (~2×); FP8 KV (long context); raise TP; newer GPU | Accuracy; cost per token rises with TP |
| **Batch too large for the SLO** | ITL tracks the Note 2 §2.1 curve exactly | Lower `max_num_seqs` | Throughput falls, cost/token rises |
| **Head-of-line blocking** | p99 ITL ≫ p50; spikes correlate with long prompts | Enable/tune chunked prefill; `long_prefill_token_threshold` | Slight TTFT regression |
| **Collective overhead** | NVLink bytes high; ITL ≫ floor at high TP; scaling sublinear | Lower TP; ensure TP stays inside one host | Less aggregate bandwidth; may not fit |
| **Kernel launch overhead** | `enforce_eager=True`; ITL floor-bound at small batch; low DRAM_ACTIVE | Enable CUDA graphs | Startup time, memory for graphs |
| **Sampling overhead** | ITL high only for requests with logprobs / guided decoding / beam | Simplify sampling; batch the constraint compilation | Feature loss |
| **Context growth within a request** | ITL rises monotonically as generation proceeds | Expected — quantify with $B S \text{KV}_{\text{tok}}$; FP8 KV to flatten it | Accuracy |
| **TP spanning hosts** | Collective time ≫ NVLink-domain estimate | Use PP across hosts, TP within | Pipeline bubbles ([Note 7](07_parallelism.md)) |

---

## Part 3: Throughput Is Too Low

The first question is not about the server at all:

```mermaid
flowchart TD
    A["Throughput too low"] --> B{"num_requests_waiting<br>≈ 0 ?"}
    B -->|yes| B1["<b>Demand-limited.</b><br>The server is not the problem.<br>Raise offered load before tuning anything"]
    B -->|no| C{"gpu_cache_usage_perc"}
    C -->|"~100% + preemptions"| C1["<b>KV-capacity-bound</b><br>FP8 KV · shorter context · more HBM · GQA model"]
    C -->|"&lt; 60%"| D{"running == max_num_seqs?"}
    D -->|yes| D1["<b>Sequence-cap-bound</b><br>↑max_num_seqs — free win"]
    D -->|no| E{"iteration_tokens<br>== budget?"}
    E -->|yes| E1["<b>Token-budget-bound</b><br>↑max_num_batched_tokens"]
    E -->|no| F{"DRAM_ACTIVE vs<br>TENSOR_ACTIVE"}
    F -->|"DRAM high"| F1["<b>Bandwidth-bound</b> — expected for decode<br>quantize · more GPUs"]
    F -->|"TENSOR high"| F2["<b>Compute-bound</b> — prefill-heavy traffic<br>more FLOPs · disaggregate"]
```

The first box matters more than the rest combined. **A large fraction of "our throughput is low"
reports are load-generator problems**, and asking "what was `num_requests_waiting`?" before
proposing any fix is both the correct engineering move and a strong signal in an interview. It is
also exactly the failure mode described in [Note 2 §5.1](02_batching.md).

| Cause | Confirming measurement | Fix | Cost of the fix |
| :--- | :--- | :--- | :--- |
| **Demand-limited** | `num_requests_waiting` ≈ 0; GPU idle between steps | Raise concurrency in the client | None — it was never a server issue |
| **KV-capacity-bound** | Cache usage ~100%, preemptions > 0 | FP8 KV; shorter `max_model_len`; more/larger GPUs; GQA-or-MLA model | Accuracy; capability; money |
| **Sequence-cap-bound** | `running == max_num_seqs` with cache usage < 60% | Raise `--max-num-seqs` | ITL rises along the §2.1 curve |
| **Token-budget-bound** | `iteration_tokens_total` pinned at the budget | Raise `--max-num-batched-tokens` | ITL spikes |
| **Bandwidth-bound** | DRAM_ACTIVE 70–80%, all caps unbound | FP8; more GPUs; higher-bandwidth part | Accuracy; money |
| **Compute-bound (prefill-heavy)** | TENSOR_ACTIVE high; prompt ≫ generation length | More FLOPs; disaggregate prefill onto compute-dense parts | Fleet complexity |
| **Wasted prefill** | Low prefix hit rate on shared-prefix traffic | Prefix caching | Isolation concerns |

---

## Part 4: Cost Per Token Is Too High

$$
\text{Cost per } 10^6 \text{ tokens} = \frac{\text{\$/GPU-hr} \times N_{\text{GPU}}}{\text{tokens/hr}} \times 10^6
= \frac{\text{\$/GPU-hr} \times N_{\text{GPU}} \times 10^6}{3600 \times \text{tok/s} \times U}
$$

where $U$ is the fraction of wall-clock time the fleet is actually serving. **$U$ is usually the
biggest term and almost never the one people optimize.** A perfectly tuned server at 25% utilization
costs four times as much per token as a mediocre one at 100%.

```mermaid
flowchart TD
    A["Cost/token too high"] --> B{"Fleet utilization U?"}
    B -->|"&lt; 50%"| B1["<b>Utilization is the lever.</b><br>consolidate · autoscale · multiplex models · spot/preemptible<br><i>up to 2–4× — larger than any kernel win</i>"]
    B -->|"&gt; 70%"| C{"TP degree minimal<br>for the model to fit?"}
    C -->|no| C1["<b>Over-parallelized</b><br>TP=8 → TP=4 nearly halves cost<br>if ITL SLO still holds"]
    C -->|yes| D{"Quantized?"}
    D -->|no| D1["<b>FP8 W8A8</b><br>~1.5–2× throughput on Hopper+"]
    D -->|yes| E{"Prefix hit rate<br>vs traffic shape?"}
    E -->|"low but shareable"| E1["<b>Prefix caching</b><br>cuts prefill cost by the shared fraction"]
    E -->|"already good"| F{"$ per TB/s of the<br>chosen accelerator?"}
    F --> F1["<b>Accelerator choice.</b><br>decode → $/TB-per-s and $/GB<br>prefill → $/PFLOP"]
```

| Lever | Typical magnitude | When it applies | Cost |
| :--- | ---: | :--- | :--- |
| Raise fleet utilization | **1.5–4×** | Any fleet under ~60% busy | Scheduling complexity, cold starts |
| Reduce TP degree to the minimum that fits | 1.5–2× | Over-provisioned latency configs | ITL rises; must re-verify SLO |
| FP8 W8A8 | 1.5–2× | Hopper or newer | Small accuracy loss; eval required |
| Weight-only INT4 | 1–3× **at low batch only** | Latency-bound, small-batch serving | *Negative* at high batch ([Note 5](05_quantization.md)) |
| FP8 KV cache | 1.2–2× | Long-context traffic | Long-context accuracy |
| Prefix caching | up to 1/(1 − shared fraction) on prefill | Shared system prompts, agents, multi-turn | Isolation |
| Right-size the model | 2–10× | When a smaller model meets quality bar | Quality; eval effort |
| Disaggregate P/D | 1.2–1.5× at scale | Large fleets, mixed traffic | Complexity, KV transfer ([Note 10](10_disaggregated_serving.md)) |
| Accelerator swap on \$/bandwidth | varies | Decode-dominated fleets | Migration cost |

**The ordering is the insight.** Utilization and model choice dwarf kernel-level work, and the
first question when handed "reduce serving cost" should be about traffic and fleet shape, not about
the engine. [Note 11](11_cost_modeling.md) works the arithmetic end to end.

---

## Part 5: A 60-Second Triage

```bash
# 1. What is the traffic actually made of? Prefill- or decode-dominated?
curl -s localhost:8000/metrics | grep -E 'request_(prompt|generation)_tokens_sum'

# 2. Where is the latency? queue vs prefill vs decode.
curl -s localhost:8000/metrics | grep -E 'request_(queue|prefill|decode)_time_seconds_sum'

# 3. Saturated, or demand-limited?
curl -s localhost:8000/metrics | grep -E 'num_requests_(running|waiting)'

# 4. At the memory ceiling? Thrashing?
curl -s localhost:8000/metrics | grep -E 'gpu_cache_usage_perc|num_preemptions_total'

# 5. Is the token budget the binding cap?
curl -s localhost:8000/metrics | grep -E 'iteration_tokens_total'

# 6. Is prefill work being wasted?
curl -s localhost:8000/metrics | grep -E 'prefix_cache_(queries|hits)_total'

# 7. Real hardware utilization — not nvidia-smi.
dcgmi dmon -e 1002,1004,1005 -c 10     # SM_ACTIVE, PIPE_TENSOR_ACTIVE, DRAM_ACTIVE
```

Then compute the ratio that interprets all of it:

```
predicted_ITL_floor = (weight_bytes + batch * context * kv_per_token) / hbm_bandwidth
observed / predicted  →  1.3–1.6 = healthy, memory-bound
                         > 2.0    = something other than memory is eating the step
```

### The Four Signatures, Side by Side

Most real incidents are one of these four, and they are distinguishable in one screen:

| Signature | TTFT | ITL | Throughput | `waiting` | `preemptions` | Cache usage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Demand-limited** | low | low | low | 0 | 0 | low |
| **Saturated (healthy)** | rising | stable | **flat at max** | > 0 | 0 | high |
| **KV thrashing** | **cliff** | spiky | **falling** | > 0 | **rising** | ~100% |
| **HOL blocking** | ok | **p99 ≫ p50** | ok | ~0 | 0 | moderate |

Reading a monitoring screenshot and naming which of the four it is — out loud, with the reason — is
close to a complete demonstration of the causal model. The distinguishing counters are
`num_preemptions_total` (separates thrashing from healthy saturation) and the ITL p99/p50 ratio
(separates head-of-line blocking from everything else).

!!! quote "Say this out loud"
    I would start by splitting the latency into queue, prefill and decode time, because under load
    TTFT is usually a queueing metric rather than a compute one. If queue time dominates, I check
    `num_requests_waiting` and `num_preemptions_total` — nonzero preemptions mean I am past the KV
    ceiling and thrashing, which is a capacity fix, not a kernel fix. If prefill dominates, I look at
    prompt length against the point where attention goes quadratic, and at the prefix cache hit rate.
    For ITL I compute the floor from bytes-per-step over bandwidth and compare: within ~1.5× of the
    floor means I am memory-bound and the only levers are fewer bytes, more bandwidth, or a smaller
    batch; much worse than the floor means something other than memory is eating the step, and I
    check p99-vs-p50 for head-of-line blocking, then CUDA graphs, collectives and sampling.

---

## Common Follow-Up Questions

**1. "TTFT is too high." Give three candidate causes and the measurement that distinguishes them.**
(a) *Queueing under saturation* — `num_requests_waiting` persistently positive while throughput is
flat. (b) *KV thrashing* — `num_preemptions_total` rising and cache usage near 100%; TTFT shows a
cliff rather than a ramp. (c) *Prefill cost itself* — `request_prefill_time_seconds` dominates
`request_queue_time_seconds`, with a long-prompt histogram. The single split that separates them is
queue time versus prefill time; the counter that separates (a) from (b) is preemptions.

**2. ITL is 25 ms and you predicted a 10 ms floor. Walk through it.**
The 2.5× gap says memory is not what is consuming the step. Check p99 versus p50 first: if p99 is
much larger, a long prefill is landing in decode steps and chunked prefill is the fix. If the
distribution is tight, check CUDA graphs (eager mode alone can double small-batch ITL), then NVLink
counters for collective overhead from too-high or host-spanning TP, then sampling — guided decoding
and logprobs both add per-step host work. If MBU turns out to be 70% after all, my floor was wrong:
most likely I used the configured context rather than the *actual* average context, which is the
usual arithmetic error.

**3. Throughput plateaued. How do you tell capacity-bound from demand-limited from bandwidth-bound?**
Three counters in order. `num_requests_waiting` ≈ 0 → demand-limited; the client is the bottleneck
and nothing on the server will help. Waiting > 0 with cache usage ~100% and rising preemptions →
capacity-bound; fix with FP8 KV, shorter context, or more memory. Waiting > 0, cache usage moderate,
DRAM_ACTIVE at 70–80% → bandwidth-bound, which is the *expected* steady state for decode, and the
only remaining moves are quantization or more GPUs.

**4. Which single metric would you add to a serving stack that lacks one?**
The queue/prefill/decode latency split, per request. Everything else in this note branches off it,
and without it you cannot tell a scheduling problem from a kernel problem — the two most common
diagnoses, with completely disjoint fixes. If I could add a second, it would be
`num_preemptions_total`, because it is the only unambiguous signal of the KV ceiling and it converts
"throughput plateaued" into "throughput plateaued *because of capacity*."

**5. Cost per token is 3× a competitor's on identical hardware. Where do you look?**
Utilization first — a fleet at 25% busy pays 4× per token regardless of how well tuned the server
is, and this is the most common answer by a wide margin. Then parallelism: TP=8 where TP=4 fits
nearly doubles cost per token for a modest ITL gain. Then quantization: FP8 on Hopper is 1.5–2× and
often simply not enabled. Then traffic shape: if prompts share prefixes and caching is off, you are
paying for prefill you could skip. Kernel-level work comes last, because it is the smallest term.

**6. A deployment has excellent p50 latency and terrible p99. What is your first hypothesis?**
Head-of-line blocking from unchunked long prefills. A single 8K prefill inflates that step by
~267 ms against a 10 ms baseline, which is invisible in the mean and dominant in the tail. Confirm by
correlating ITL spikes with prompt-length outliers, then enable or tighten chunked prefill. The
second hypothesis is preemption-and-recompute, which produces TTFT tail rather than ITL tail — so
check *which* percentile is bad before choosing between them.

**7. You suspect the load generator, not the server. How do you prove it?**
Show that the server was never saturated: `num_requests_waiting` at zero and `num_requests_running`
well below both `max_num_seqs` and the KV-derived $B_{\max}$, while GPU DRAM_ACTIVE sits low between
steps. Then demonstrate it constructively — raise client concurrency and show throughput rising
roughly linearly, which it cannot do if the server were the constraint. That pair of observations
is what turns "I think it's the client" into a finding.

**8. How do you choose between fixing TTFT and fixing ITL when they trade off?**
By the traffic's output-length distribution, because it decides which one owns the wall clock. With
a 1K prompt and a 500-token answer, decode owns ~99% of end-to-end latency, so ITL wins and chunked
prefill is right. With a 30K prompt and a 100-token answer, prefill owns roughly half, so TTFT wins
and larger chunks are right. When both matter and the traffic is genuinely bimodal, the answer stops
being a knob and becomes routing: separate pools per traffic class, which is the entry point to
[Note 10](10_disaggregated_serving.md).
