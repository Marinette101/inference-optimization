# Note 11: Cost Modeling

Every optimization in these notes eventually has to answer to one number. This note builds that
number from the ground up, shows which terms actually move it, and — the part that matters most —
shows that **the largest term is usually not the one engineers optimize.**

!!! warning "Provenance: prices are the least durable numbers here"
    GPU rental prices vary by **3–5×** between hyperscaler on-demand, neocloud, and committed-use
    contracts, and they move quarter to quarter. Everything below uses **\$3.00/GPU-hour for H100** as
    a working figure, chosen as a mid-range neocloud/committed rate. **Substitute your own price; the
    structure of the argument is what transfers.** Throughput figures come from the Note 1–3 model at
    70% memory-bandwidth utilization.

---

## Part 1: The Formula

$$
\boxed{\;\text{Cost per } 10^6 \text{ output tokens} = \frac{p \times N_{\text{GPU}} \times 10^6}{3600 \times \text{tok/s} \times U}\;}
$$

| Symbol | Meaning | Typical range | Who controls it |
| :--- | :--- | :--- | :--- |
| $p$ | \$ per GPU-hour | 1.5 – 12 | Procurement |
| $N_{\text{GPU}}$ | GPUs per replica (= TP × PP) | 1 – 16 | Serving config ([Note 7](07_parallelism.md)) |
| tok/s | Output tokens/s per replica at capacity | 1,000 – 10,000 | Everything in Notes 1–8 |
| $U$ | Fraction of wall-clock time actually serving | **0.2 – 0.9** | Fleet architecture |

**Four terms, and $U$ has the widest range of any of them.** A perfectly tuned server at 25%
utilization costs more per token than a mediocre one at 90%. Hold that thought through Part 3.

---

## Part 2: Worked Models

### 2.1 Llama 3 8B on One H100, 2K Context

From [Note 2 §2.1](02_batching.md), at the KV-capacity ceiling ($B \approx 202$), step time is
$(16.1 + 54.4)/2.345 = 30.1$ ms, so throughput is $202/30.1\ \text{ms} = 6{,}720$ tok/s.

| Utilization $U$ | Cost per 1M output tokens |
| ---: | ---: |
| 1.00 (theoretical) | **\$0.124** |
| 0.70 (well-run fleet) | \$0.177 |
| 0.40 (typical) | **\$0.310** |
| 0.25 (peak-provisioned, diurnal traffic) | \$0.496 |

### 2.2 Llama 3 70B on 8×H100 (TP=8), 8K Context, Batch 128

Per GPU per step: 17.65 GB of weights + 42.9 GB of KV = 60.6 GB, ÷ 2.345 TB/s = 25.8 ms →
**4,950 tok/s**. With 8 GPUs at \$3/hr = \$24/hr:

| Configuration | tok/s | Cost per 1M output tokens ($U = 1$) | at $U = 0.4$ |
| :--- | ---: | ---: | ---: |
| bf16 weights, bf16 KV | 4,950 | **\$1.347** | \$3.37 |
| **FP8 weights, FP8 KV** | **9,900** | **\$0.673** | \$1.68 |
| FP8 + 1.5× batch (freed capacity) | ~12,000 | \$0.556 | \$1.39 |

!!! tip "A sanity check that validates the whole model"
    Public API pricing for 70B-class open models sits around **\$0.60–0.90 per 1M output tokens.**
    The bf16 configuration predicts \$1.35 at 100% utilization — impossible to reconcile with the
    market. The FP8 configuration predicts \$0.67, which lands squarely in the published range.
    **The market price implies FP8 and high utilization**, and being able to derive that from first
    principles — rather than looking it up — is exactly the kind of reasoning this whole note series
    is for.

### 2.3 Input Tokens Cost Far Less Than Output Tokens

Prefill is compute-bound and processes thousands of tokens per weight read; decode is memory-bound
and processes one per sequence. The cost asymmetry is direct:

| | Prefill (input) | Decode (output) |
| :--- | ---: | ---: |
| 70B on 8×H100 at 50% MFU | 28,000 input tok/s | 4,950 output tok/s |
| Cost per 1M tokens at $U = 1$ | **\$0.238** | **\$1.347** |
| Ratio | 1× | **5.6×** |

Published APIs typically charge 2–4× more for output than input, so the model slightly overstates
the gap — the difference is that providers batch prefill extremely well and that pricing reflects
market position as well as cost. But **the direction and order of magnitude are right, and they are
derivable**: output tokens are expensive because decode wastes the chip, exactly as
[Note 1](01_prefill_vs_decode.md) says.

The corollary matters for product decisions: **a long prompt is cheap; a long answer is not.** RAG
that stuffs 30K tokens of context into the prompt is far cheaper than it looks, and a
chain-of-thought that generates 3,000 reasoning tokens is far more expensive.

### 2.4 Long Context Costs Linearly

At the KV ceiling, $B \propto 1/S$ while step time is constant (the KV budget is fully consumed
either way), so throughput $\propto 1/S$ and **cost per output token is linear in context length**:

| Context | $B_{\max}$ (8B, 1×H100) | tok/s | Cost per 1M output tokens ($U = 1$) |
| ---: | ---: | ---: | ---: |
| 2,048 | 202 | 6,720 | **\$0.124** |
| 8,192 | 50 | 1,663 | \$0.501 |
| 32,768 | 12 | 399 | \$2.09 |
| 131,072 | 3 | 100 | **\$8.33** |

A 64× longer context costs 64× more per output token. This is the arithmetic behind long-context
pricing tiers, and it is worth being able to produce, because it reframes "should we support 128K
context?" as a unit-economics question rather than a capability one.

---

## Part 3: Utilization Dominates

### 3.1 Why $U$ Is Usually Low

| Cause | Typical effect on $U$ |
| :--- | :--- |
| Diurnal traffic (3–5× peak-to-trough) provisioned for peak | 0.3 – 0.5 |
| Headroom reserved for failover and traffic spikes | ×0.8 |
| Cold-start latency preventing tight autoscaling | ×0.8 – 0.9 |
| Fragmentation: many models, each under-loaded | 0.1 – 0.4 |
| Reserved capacity for a customer that is not using it | arbitrarily bad |

A fleet at $U = 0.3$ is common and is a **3.3× cost multiplier** — larger than FP8, larger than
speculative decoding, larger than any kernel-level improvement in these notes, and typically
achievable without touching the engine at all.

### 3.2 The Levers, Ranked by Magnitude

| Rank | Lever | Magnitude | Cost / risk |
| ---: | :--- | ---: | :--- |
| 1 | **Right-size the model** — does the task need 70B? | **2–10×** | Quality; evaluation effort |
| 2 | **Raise fleet utilization** — consolidate, autoscale, multiplex, backfill with batch work | **1.5–4×** | Scheduling complexity, cold starts |
| 3 | **FP8 W8A8 + FP8 KV** | 1.5–2× | Small accuracy loss; evaluation required |
| 4 | **Minimize TP** to what actually fits and meets SLO | 1.5–2× | ITL rises; re-verify SLO |
| 5 | **Prefix caching** on shared-prefix traffic | up to $1/(1 - f_{\text{shared}})$ on prefill | Tenant isolation |
| 6 | Reduce served context length / cap `max_model_len` | linear in $S$ | Capability |
| 7 | Committed-use or spot capacity | 1.3–3× on $p$ | Commitment risk; preemption handling |
| 8 | Disaggregation at scale | 1.2–1.5× | Two fleets, routing, version coupling |
| 9 | Speculative decoding | 1.0–2× at low batch, ~1 at high | Regime-dependent ([Note 8](08_speculative_decoding.md)) |
| 10 | Kernel and scheduler tuning | 1.05–1.3× | Engineering time |

**The ordering is the deliverable.** When handed "reduce serving cost by 40%," the correct first
moves are model choice and fleet utilization, and the engine tuning that feels like the real work is
at the bottom. Saying that out loud, in that order, is a stronger answer than any individual
technique.

### 3.3 The Interaction Nobody Mentions

Confidential computing, cold starts and utilization form a loop that is worth tracing because it is
non-obvious and it comes from my own domain:

```mermaid
flowchart LR
    CC["Confidential computing<br>slows weight loading<br>(the one big encrypted transfer)"] --> CS["Cold start<br>rises from ~30 s to minutes"]
    CS --> AS["Autoscaling becomes<br>less responsive"]
    AS --> PROV["Provision for peak<br>instead of tracking demand"]
    PROV --> U["<b>U falls from ~0.6 to ~0.35</b>"]
    U --> COST["<b>Cost per token rises ~1.7×</b>"]
    COST -.->|"the real bill for CC is here,<br>not in the crypto"| CC
```

The steady-state performance cost of confidential computing is unmeasurable
([Note 9](09_confidential_computing.md)), but its *cost* impact can be substantial and arrives
entirely through elasticity. That reframing — the overhead shows up in the utilization term, not the
throughput term — is the kind of second-order reasoning that is hard to fake and easy to demonstrate.

---

## Part 4: Choosing an Accelerator

The right metric depends on which phase dominates, and it is almost never \$/FLOP for a chat-shaped
workload:

| GPU | $/hr* | bf16 TFLOP/s | TB/s | GB | $/PFLOP·hr | **$ per TB/s·hr** | \$/GB·hr |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A100 80GB | 2.00 | 312 | 2.04 | 80 | 6.41 | 0.98 | **0.025** |
| L40S | 1.20 | 362 | 0.864 | 48 | 3.31 | **1.39** ✗ | 0.025 |
| H100 80GB | 3.00 | 989 | 3.35 | 80 | **3.03** | 0.90 | 0.038 |
| H200 141GB | 4.00 | 989 | 4.8 | 141 | 4.04 | **0.83** ✓ | 0.028 |

\* Illustrative mid-range rates; substitute yours.

- **Decode-dominated fleet** → minimize **\$ per TB/s** (step time) and **$/GB** (concurrency).
  H200 wins on both against H100 despite costing more, because it has 43% more bandwidth and 76%
  more memory at identical FLOPs.
- **Prefill-dominated fleet** → minimize **$/PFLOP**. H100 wins; H200's extra bandwidth is wasted.
- **L40S is the trap.** It looks cheap and has respectable FLOPs, but its 0.864 TB/s makes it the
  worst \$ per TB/s in the table — 55% worse than H200. For decode it is a poor deal at any price,
  which is precisely the mistake that comparing on \$/FLOP produces.

**"For decode, the hardware metric is dollars per unit of bandwidth, not dollars per FLOP" is the
single most transferable sentence in this note**, and it falls straight out of
[Note 1](01_prefill_vs_decode.md).

---

## Part 5: The "Reduce Serving Cost" Playbook

```mermaid
flowchart TD
    A["Mandate: reduce cost/token"] --> B["<b>1. Measure U and the traffic shape.</b><br>input:output ratio · context distribution · diurnal pattern"]
    B --> C{"U &lt; 0.6?"}
    C -->|yes| C1["<b>Fix utilization first.</b><br>consolidate models · autoscale ·<br>backfill troughs with batch work<br><i>1.5–4×</i>"]
    C -->|no| D{"Smaller model<br>meets the quality bar?"}
    D -->|yes| D1["<b>Right-size.</b> <i>2–10×</i><br>the largest single lever"]
    D -->|no| E{"FP8 enabled?"}
    E -->|no| E1["<b>FP8 W8A8 + FP8 KV.</b> <i>1.5–2×</i>"]
    E -->|yes| F{"TP minimal for<br>fit + SLO?"}
    F -->|no| F1["<b>Reduce TP.</b> <i>1.5–2×</i>"]
    F -->|yes| G{"Shared prefixes<br>in the traffic?"}
    G -->|yes| G1["<b>Prefix caching + prefix-aware routing</b>"]
    G -->|no| H["Now tune the engine.<br><i>1.05–1.3× — the smallest term</i>"]
```

### The Metrics to Report

Cost per token alone hides too much. Report:

| Metric | Why |
| :--- | :--- |
| **Cost per 1M input / output tokens, separately** | They differ ~5× and are driven by different phases |
| **Cost per request** at the traffic's actual length distribution | The number the business actually pays |
| **Cost per SLO-meeting request (goodput)** | Throughput bought by breaching latency is not free |
| **Fleet utilization $U$** | The dominant term; must be visible or it will not be managed |
| **Cost per replica-hour vs cost per token** | Separates procurement wins from engineering wins |

The goodput row deserves emphasis: **it is always possible to make cost per token look better by
raising batch size until latency breaches the SLO.** Reporting cost per SLO-meeting request instead
makes that trade honest, and it is the metric that keeps the whole optimization exercise pointed at
something real.

!!! quote "Say this out loud"
    Cost per million tokens is GPU-hourly rate times GPUs per replica, divided by tokens per second
    times utilization — and utilization has the widest range of the four terms, so a well-tuned
    server at 25% busy costs more per token than a mediocre one at 90%. For a 70B on 8×H100 at
    \$3/GPU-hour, bf16 gives about \$1.35 per million output tokens at full utilization, and FP8
    weights plus FP8 KV roughly halves that to \$0.67 — which is exactly where public API pricing for
    70B-class models sits, so the market price implies FP8 and high utilization. Output tokens cost
    about five times input tokens because prefill is compute-bound and amortizes the weight read
    across thousands of tokens while decode does not, and cost scales linearly with context length
    because concurrency scales as one over context. So when the mandate is to reduce cost, the levers
    in order are model right-sizing, fleet utilization, FP8, and minimizing tensor parallelism —
    kernel tuning is the smallest term, not the first move.

---

## Common Follow-Up Questions

**1. Derive cost per million tokens for a 70B on 8×H100.**
Eight GPUs at $3/hour is $24/hour. Per GPU per decode step at batch 128 and 8K context: 17.65 GB
of weights plus 42.9 GB of KV, 60.6 GB total, divided by 2.345 TB/s effective gives 25.8 ms, so
128/25.8 ms ≈ 4,950 output tok/s. At full utilization that is $(24 \times 10^6) / (3600 \times 4950)
= 1.35$, i.e. **\$1.35 per million output tokens**. At a realistic 40% utilization it is \$3.37. With FP8 weights
and FP8 KV the bytes roughly halve and the cost falls to about \$0.67 at full utilization.

**2. What is the single biggest lever on serving cost?**
Model choice, then utilization — and neither is an engine setting. Serving a 8B instead of a 70B is
2–10× if quality allows; raising a fleet from 30% to 80% utilization is 2.7×. Both dwarf FP8 (1.5–2×)
and anything at the kernel level (1.05–1.3×). The most common failure in cost work is starting at the
bottom of that list because it is the most technically interesting part.

**3. Why do providers charge more for output tokens than input tokens?**
Because they cost more to produce, by roughly the ratio the roofline predicts. An input token is
processed in prefill alongside thousands of others sharing one weight read, at ~28,000 tok/s on
8×H100 for a 70B. An output token requires its own full pass over the weights, at ~5,000 tok/s. The
model gives about 5.6×; published pricing is typically 2–4×, the difference being excellent prefill
batching and market positioning. The product consequence is that long prompts are cheap and long
generations are not.

**4. Cost per token doubled when we enabled 32K context. Explain.**
Concurrency is KV budget divided by (KV per token × context), so it scales as $1/S$; step time at
the ceiling is unchanged because the KV budget is fully consumed either way. Throughput therefore
scales as $1/S$ and cost per token is linear in context. Going 2K → 32K is 16× on paper; a doubling
suggests only part of the traffic actually used the longer context, which is checkable from the
prompt-length histogram. The fixes are FP8 KV cache (2× capacity back), routing long requests to a
separate pool, or pricing long context differently.

**5. Which accelerator for a decode-heavy fleet?**
Compare on dollars per TB/s and dollars per GB, not dollars per FLOP, because decode is
bandwidth-bound and capacity-capped. On illustrative rates, H200 beats H100 on both — 43% more
bandwidth and 76% more memory at identical FLOPs — despite a higher hourly price. L40S is the
cautionary case: cheap, decent FLOPs, but 0.864 TB/s makes it the worst dollars-per-bandwidth in the
comparison, so it is a poor decode part at any price. That inversion is exactly what
\$/FLOP comparisons get wrong.

**6. How does confidential computing affect cost per token?**
Not through the throughput term, which is essentially unaffected because compute happens inside HBM
where there is no per-access encryption. It affects the *utilization* term: CC slows weight loading —
the one large encrypted transfer — which lengthens cold starts, which makes autoscaling less
responsive, which pushes you toward peak provisioning. A drop from 60% to 35% utilization is a 1.7×
cost increase, far larger than any measurable steady-state overhead. The mitigations are therefore
quantizing the weights to shrink the transfer, caching them node-locally, and keeping capacity warm.

**7. Is it ever worth raising batch size past the ITL SLO?**
Only if the SLO is not real, and that is a question about the product, not the server. Otherwise you
are buying throughput by producing requests that miss their target, and the honest metric is goodput
— cost per SLO-meeting request — which does not improve. Reporting only cost per token makes this
trade invisible, which is why goodput belongs in the metric set. The legitimate version of this move
is traffic classes: a separate, larger-batch pool for latency-tolerant work such as batch
summarization, priced accordingly.

**8. You are asked to cut cost 40% in a quarter. What is the plan?**
First week: measure utilization, the input:output token ratio, and the context distribution — nothing
else can be prioritized without them. If utilization is under 60%, consolidate and backfill troughs
with batch work; that alone can reach 40%. In parallel, enable FP8 W8A8 and FP8 KV behind an
evaluation gate, which is 1.5–2× and low-risk on Hopper. Then check whether TP can drop now that FP8
halved weight memory — often TP=8 becomes TP=4, which is nearly 2×. Only after those would I look at
speculative decoding or kernel tuning, and I would say so up front, because sequencing the work
correctly is most of the value.
