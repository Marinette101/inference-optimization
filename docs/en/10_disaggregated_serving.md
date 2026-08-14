# Note 10: Disaggregated Prefill/Decode Serving

If prefill and decode are two different machines ([Note 1](01_prefill_vs_decode.md)), the obvious
question is why they run on the same one. Disaggregated serving answers "they should not": prefill
runs on one pool, decode on another, and the KV cache is shipped between them.

The argument is clean and the implementation is not. This note derives **why disaggregation follows
from Note 1**, computes **the KV transfer cost and the condition under which it can be hidden**,
derives **the P:D ratio and shows it spans two orders of magnitude across traffic types**, and —
most importantly — states **when chunked prefill in a single pool is the better answer**, which is
more often than the literature's headline numbers suggest.

!!! info "Provenance"
    Mechanism follows vLLM's `KVConnector` interface (v0.9–v0.10) and the DistServe / Splitwise /
    Mooncake line of work. Speedup figures from those papers are measured against
    *non-chunked-prefill* baselines; the gain over a well-tuned chunked-prefill single pool is
    substantially smaller, and Part 5 says so explicitly.

---

## Part 1: Why It Follows From Note 1

Co-locating the phases forces a single configuration onto two workloads with opposite requirements:

| | Prefill wants | Decode wants | Co-located compromise |
| :--- | :--- | :--- | :--- |
| Bottleneck | FLOPs | HBM bandwidth | Neither optimized |
| Ideal hardware | Highest \$/PFLOP | Highest \$/(TB/s) and \$/GB | One SKU for both |
| Ideal batch | Small — already compute-bound | Large — amortize weights | A single `max_num_seqs` |
| Ideal parallelism | TP for latency; PP acceptable | TP for bandwidth | One TP degree |
| Scaling driver | Input token rate | Output token rate | One replica count |
| SLO | TTFT | ITL | One scheduler balancing both |

Every row is a forced compromise. Disaggregation removes all six at once, and that is the entire
argument:

```mermaid
flowchart LR
    REQ["Request"] --> R["Router<br><i>revision-aware,<br>prefix-cache-aware</i>"]
    R --> P["<b>Prefill pool</b><br>compute-dense SKU<br>TP tuned for TTFT<br>small batches<br>scales with <b>input</b> token rate"]
    P -->|"<b>KV cache transfer</b><br>2.68 GB for 8K on a 70B"| D["<b>Decode pool</b><br>bandwidth/capacity-dense SKU<br>large batches<br>scales with <b>output</b> token rate"]
    D --> OUT["Stream to client"]
```

Note especially that **head-of-line blocking disappears by construction** — a decode pool never
contains a prefill — rather than being mitigated by chunking. That is a qualitative difference, and
it is the strongest technical claim in favour of disaggregation.

---

## Part 2: The KV Transfer Cost

### 2.1 How Much Data

Prefill produces the whole KV cache for the prompt, and all of it must reach the decode instance:

$$
\text{transfer bytes} = \text{KV}_{\text{tok}} \times S_{\text{in}}
$$

| Model | 2K prompt | 8K prompt | 32K prompt |
| :--- | ---: | ---: | ---: |
| Llama 3 8B | 256 MiB | 1.0 GiB | 4.0 GiB |
| Llama 3 70B | 640 MiB | **2.5 GiB** | 10 GiB |
| DeepSeek-V3 (MLA) | 137 MiB | 550 MiB | 2.2 GiB |

The MLA row is worth pausing on: **MLA reduces KV transfer by the same ~57× it reduces KV storage**,
which makes disaggregation dramatically cheaper for MLA models. Architecture and serving topology
are not independent choices.

### 2.2 How Long It Takes

| Fabric | Effective bandwidth | 2.5 GiB (70B, 8K) |
| :--- | ---: | ---: |
| NVLink (same node) | ~450 GB/s | **6 ms** |
| 800 Gbps IB / RoCE | ~100 GB/s | 27 ms |
| 400 Gbps IB / RoCE | ~50 GB/s | **54 ms** |
| 100 GbE | ~12 GB/s | 224 ms |
| 25 GbE | ~3 GB/s | **895 ms** |

Against a TTFT budget where the prefill itself costs ~292 ms (8K on 70B at 8×H100, 50% MFU), a
54 ms transfer is an 18% regression — tolerable but not free — and 895 ms over 25 GbE is fatal.
**Disaggregation is a fabric-dependent architecture**, and "what is the interconnect between the
pools?" is the first question to ask about any proposal to adopt it.

### 2.3 Layer-Wise Overlap, and the Condition for It to Work

The transfer does not have to happen after prefill. KV for layer $\ell$ is final as soon as layer
$\ell$ is computed, so it can be sent while layers $\ell{+}1 \dots N$ are still running. With 80
layers, only the last layer's KV is exposed.

The condition for full hiding is transfer time < compute time. Writing both out, **the prompt length
cancels**:

$$
R = \frac{T_{\text{transfer}}}{T_{\text{prefill}}}
= \frac{\text{KV}_{\text{tok}} \cdot S / \beta_{\text{net}}}{2PS / \pi_{\text{eff}}}
= \frac{\text{KV}_{\text{tok}} \cdot \pi_{\text{eff}}}{2P \cdot \beta_{\text{net}}}
$$

$R < 1$ means the transfer hides completely behind compute, for prompts of *any* length.

| Setup | $\text{KV}_{\text{tok}}$ | $\pi_{\text{eff}}$ | $\beta_{\text{net}}$ | $R$ | Hideable? |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 70B, 8×H100, 400G IB | 320 KiB | 3.96 PFLOP/s | 50 GB/s | **0.18** | ✓ comfortably |
| 8B, 1×H100, 400G IB | 128 KiB | 0.49 PFLOP/s | 50 GB/s | **0.08** | ✓ |
| 70B, 8×H100, 25 GbE | 320 KiB | 3.96 PFLOP/s | 3 GB/s | **3.06** | ✗ transfer dominates |
| 70B, 8×H100, NVLink | 320 KiB | 3.96 PFLOP/s | 450 GB/s | 0.02 | ✓ trivially |

That $R$ is independent of prompt length is a genuinely useful result: **you can decide whether
disaggregation is viable on a given fabric from model dimensions and hardware alone, without knowing
the traffic.** It is the calculation to do before any of the operational work.

The second-order costs that layer-wise overlap does not remove: the receiving side must have KV
blocks allocated before the transfer starts (so decode-pool capacity gates prefill admission), and
the last layer plus handshake is exposed. Budget 5–15 ms of unavoidable overhead on a good fabric.

---

## Part 3: The P:D Ratio

### 3.1 Deriving It

Each pool has a characteristic throughput in its own currency:

$$
\text{prefill pool: } \frac{\pi_{\text{eff}}}{2P} \ \text{input tokens/s}
\qquad
\text{decode pool: } \frac{B}{T_{\text{step}}} \ \text{output tokens/s}
$$

For 70B on 8×H100 at 50% MFU: prefill ≈ **28,000 input tok/s** per instance. Decode at $B = 128$,
8K context: 60.6 GB per GPU per step ÷ 2.345 TB/s (70% MBU) ≈ 25.8 ms → **4,950 output tok/s** per instance.

With traffic whose input:output token ratio is $r = S_{\text{in}} / N_{\text{out}}$:

$$
\frac{P}{D} = r \times \frac{4{,}950}{28{,}000} = 0.18\,r
$$

### 3.2 It Spans Two Orders of Magnitude

| Workload | $S_{\text{in}}$ | $N_{\text{out}}$ | $r$ | **P : D** |
| :--- | ---: | ---: | ---: | :--- |
| Chat | 1,000 | 500 | 2 | **1 : 3** |
| Agent / tool-calling | 4,000 | 200 | 20 | **7 : 2** |
| RAG question answering | 8,000 | 200 | 40 | **7 : 1** |
| Document summarization | 30,000 | 300 | 100 | **18 : 1** |
| Creative generation | 200 | 2,000 | 0.1 | **1 : 57** |

**A factor of 1,000 between the extremes.** No single co-located configuration can be right for more
than one of these, and the ratio also shifts through the day as traffic mix changes. *This* is the
strongest practical argument for disaggregation — not raw speed, but the ability to track a moving
optimum by scaling two pools independently. It is also exactly the requirement that motivates
`DisaggregatedSet`-style orchestration, where two differently-shaped groups scale independently but
must roll together.

---

## Part 4: What Disaggregation Costs

| Cost | Detail | Mitigation |
| :--- | :--- | :--- |
| **KV transfer** | 2.68 GB per 8K request on a 70B; 54 ms on 400G IB | Layer-wise overlap; MLA/GQA; FP8 KV |
| **Fabric requirement** | $R < 1$ demands RDMA-class networking | Compute $R$ before committing |
| **Version coupling** | Prefill and decode must agree on model revision, KV layout, quantization. Rolling one alone is a **correctness bug**, not a performance one | Revision-aware routing; coordinated rollout |
| **Routing complexity** | The router must pair P and D, respect revisions, and preserve prefix-cache locality | llm-d, Dynamo, Mooncake-style routers |
| **Prefix caching gets harder** | Cached prefixes live in the prefill pool; hits depend on routing the same prefix to the same instance | Prefix-aware routing; a shared KV store (LMCache) |
| **Two fleets to operate** | Separate scaling, monitoring, capacity planning, failure domains | Higher operational floor |
| **Decode capacity gates prefill** | Blocks must be allocated on the receiver before transfer | Backpressure from D to P |

The version-coupling row is the one that promotes this from a performance topic to a correctness
one, and it is worth saying explicitly: **a prefill server hands a KV cache to a decode server, and
the two must agree on layout, quantization and model revision. Rolling one without the other
produces wrong output, not slow output.** That is why the orchestration answer is a coordinated,
revision-aware rollout of two coupled groups rather than two independent Deployments.

---

## Part 5: When Chunked Prefill Is the Better Answer

The honest comparison, which the papers' headline numbers do not make:

| | Chunked prefill, one pool | Disaggregation |
| :--- | :--- | :--- |
| Eliminates HOL blocking | Mostly — bounded ITL bumps | **Completely — by construction** |
| Independent P:D scaling | ✗ | **✓ — the real win** |
| Heterogeneous hardware per phase | ✗ | ✓ |
| KV transfer cost | **none** | 6–54 ms, or fatal on a slow fabric |
| Prefix caching | Straightforward | Requires prefix-aware routing |
| Operational complexity | **One fleet** | Two coupled fleets + router |
| Correctness risk from rollout | None | Version coupling |
| Deployment size where it pays | Any | **Large** |

DistServe and Splitwise report large goodput gains — up to ~4× in DistServe's case — but those are
against baselines *without* chunked prefill, where a single long prefill blocks the whole decode
batch. Against a well-tuned single pool with chunked prefill, the realistic gain is more like
**1.2–1.5×**, and it comes mostly from independent scaling and hardware specialization rather than
from removing HOL blocking.

So the decision rule:

```mermaid
flowchart TD
    A["Considering disaggregation"] --> B{"Is chunked prefill<br>already tuned?"}
    B -->|no| B1["<b>Do that first.</b><br>Most of the ITL win,<br>zero infrastructure cost"]
    B -->|yes| C{"Compute R = KV_tok·π/(2P·β_net)<br>Is R &lt; 1?"}
    C -->|no| C1["<b>Fabric is too slow.</b><br>Fix the network or stop"]
    C -->|yes| D{"Is the P:D ratio<br>far from 1, or shifting?"}
    D -->|no| D1["<b>Little to gain.</b><br>Complexity is not repaid"]
    D -->|yes| E{"Enough scale for<br>two pools to be<br>independently useful?"}
    E -->|no| E1["<b>Too small.</b><br>Fixed overhead dominates"]
    E -->|yes| F["<b>Disaggregate.</b><br>Budget for revision-aware routing<br>and coordinated rollout"]
```

**"Have you tuned chunked prefill first?" is the right first question**, and being the person who
asks it — rather than the person who proposes the fashionable architecture — is the better signal.

---

## Part 6: Implementations

| Layer | Options | Notes |
| :--- | :--- | :--- |
| KV transfer in vLLM | `KVConnectorBase_V1` implementations | `vllm/distributed/kv_transfer/` |
| RDMA transport | NIXL | The current default for high-performance P→D |
| KV store / offload | LMCache | Adds cross-instance and CPU/disk tiers |
| Full stack | llm-d, NVIDIA Dynamo, Mooncake | Router + P/D pools + KV store |
| Orchestration | LeaderWorkerSet + DisaggregatedSet | Two differently-shaped, version-coupled groups |

```bash
# Prefill instance
vllm serve meta-llama/Llama-3.1-70B-Instruct --port 8100 \
  --tensor-parallel-size 8 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'

# Decode instance
vllm serve meta-llama/Llama-3.1-70B-Instruct --port 8200 \
  --tensor-parallel-size 8 --max-num-seqs 256 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
```

The orchestration requirement — two groups of differing shape, scaled independently but rolled
together, with revision-aware routing so a request's prefill and decode land on the same revision —
is precisely what `DisaggregatedSet` was designed to express, and it is why it creates one
LeaderWorkerSet per role per revision rather than reusing a single rollout mechanism. That is the
direct bridge from these notes to my LWS notes.

!!! quote "Say this out loud"
    Disaggregation follows directly from prefill and decode being bound by different resources: one
    pool sized for FLOPs and TTFT, one for bandwidth and ITL, each with its own batch size,
    parallelism, hardware and replica count — and head-of-line blocking disappears by construction
    because a decode pool never contains a prefill. The cost is shipping the KV cache: 2.68 GB for an
    8K prompt on a 70B, which is 54 ms on 400 Gbps InfiniBand. That can be hidden by transferring
    layer by layer as prefill computes, and the condition is $R = \text{KV}_{\text{tok}} \pi / (2P
    \beta_{\text{net}}) < 1$, which is 0.18 for that setup and — usefully — independent of prompt
    length. The real payoff is independent scaling: the optimal prefill-to-decode ratio is about 1:3
    for chat and 18:1 for summarization, a factor of a thousand that no co-located configuration can
    track. But I would tune chunked prefill first, because it captures most of the latency win at
    zero infrastructure cost, and the honest gain over a well-tuned single pool is more like 1.2–1.5×
    rather than the 4× measured against non-chunked baselines.

---

## Common Follow-Up Questions

**1. Why disaggregate prefill and decode?**
Because they are bound by different resources and every co-located knob is a compromise: prefill is
compute-bound and wants small batches and FLOP-dense hardware, decode is bandwidth-bound and wants
large batches and bandwidth-dense hardware, and they scale with input and output token rate
respectively. Splitting them lets each be sized, batched, parallelized and scaled independently, and
removes head-of-line blocking structurally rather than mitigating it. The cost is shipping the KV
cache between pools.

**2. Compute the KV transfer cost for an 8K prompt on Llama 3 70B.**
KV per token is 320 KiB, so 8,192 tokens is 2.68 GB. Over 400 Gbps InfiniBand at ~50 GB/s effective
that is 54 ms, against a prefill that itself takes ~292 ms — an 18% TTFT regression if done
naively. Transferring layer by layer as prefill proceeds hides nearly all of it; the condition for
full hiding is $R = \text{KV}_{\text{tok}}\pi_{\text{eff}} / (2P\beta_{\text{net}}) < 1$, which is
0.18 here. On 25 GbE, $R$ is 2.96 and disaggregation is not viable at all.

**3. How do you choose the prefill-to-decode ratio?**
From the traffic's input-to-output token ratio and each pool's throughput in its own currency. A
70B prefill instance on 8×H100 does ~28,000 input tok/s; a decode instance at batch 128 and 8K
context does ~4,950 output tok/s; so P:D ≈ 0.18 × (input tokens / output tokens). Chat at 1K in and
500 out gives 1:3; summarization at 30K in and 300 out gives 18:1. The spread is a factor of a
thousand and it moves through the day, which is why independent scaling — not raw speed — is the
main argument for the architecture.

**4. When is chunked prefill the better answer?**
Almost always as the first move, and often as the final one. It captures most of the ITL benefit at
zero infrastructure cost, with no KV transfer, no fabric requirement, no version coupling between
pools, and one fleet to operate. Disaggregation earns its complexity when the deployment is large
enough for two pools to be independently useful, the fabric is fast enough that $R < 1$, and the P:D
ratio is far from 1 or shifting. The published 4× figures are measured against non-chunked
baselines; against a tuned single pool the gain is more like 1.2–1.5×.

**5. What is the correctness risk in disaggregated serving?**
Version coupling. A prefill server hands a KV cache to a decode server, and the two must agree on
model revision, KV layout and quantization. Rolling the prefill pool without the decode pool
produces *wrong output*, not slow output — and readiness probes will not catch it. That is why the
routing must be revision-aware and the rollout coordinated across both pools, and why the
orchestration answer is one coupled group per revision per role rather than two independent
Deployments.

**6. How does prefix caching interact with disaggregation?**
It gets harder, in a way worth anticipating. Cached prefixes live in whichever prefill instance
computed them, so a hit requires routing the same prefix to the same instance — the router must be
prefix-aware, not just load-aware, and that conflicts with load balancing. The alternatives are a
shared KV store such as LMCache so any prefill instance can hit, or consistent hashing on the
prompt prefix. Either way it is additional machinery that a single pool does not need.

**7. Would you use different hardware for the two pools?**
That is one of the better reasons to disaggregate. Prefill is compute-bound, so the metric is
dollars per PFLOP; decode is bandwidth- and capacity-bound, so the metric is dollars per TB/s and
per GB. An H200 with 141 GB and 4.8 TB/s is a better decode part than an H100 while offering
identical FLOPs — pointless for a co-located deployment, valuable for a decode pool. Co-location
forces one SKU to serve both profiles, which is a compromise nobody would choose deliberately.

**8. How does this connect to multi-host serving topologies?**
Disaggregation multiplies the orchestration requirements of multi-host serving rather than replacing
them. Each pool may itself span hosts with TP inside a host and PP across, so you need gang
scheduling and rank identity per group; and now you additionally need two *differently shaped*
groups scaled independently but rolled in lockstep, with revision-aware traffic routing. That is
exactly the requirement `DisaggregatedSet` layers on top of LeaderWorkerSet, and it is why it
creates one LWS per role per revision rather than reusing a single partition-based rollout.
