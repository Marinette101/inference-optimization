# Note 7: Parallelism for Serving

Training parallelism and serving parallelism are chosen for different reasons, and importing
training intuition is how people end up with TP=8 on a model that fits in two GPUs. In training you
parallelize to fit a batch and to finish in wall-clock time. **In serving you parallelize for three
distinct reasons, and knowing which one applies determines the right strategy.**

| Reason to parallelize | The binding resource | The right dimension |
| :--- | :--- | :--- |
| The weights do not fit | HBM capacity | TP first, then PP across hosts |
| ITL is above the SLO | HBM **bandwidth** — decode is memory-bound | **TP** — it divides bytes per GPU |
| Not enough KV budget for target concurrency | HBM capacity again | TP (frees weight memory), or fewer/shorter sequences |
| Throughput is below target and each replica fits | Nothing on one GPU | **More replicas** — not more parallelism |

The last row is where money is usually wasted. Adding tensor parallelism to a model that already
fits does buy latency, but at a superlinear cost per token, and replicas would have bought
throughput linearly. [Note 11](11_cost_modeling.md) puts numbers on that trade.

!!! info "Provenance"
    Collective cost estimates assume NVLink 4 (H100, ~450 GB/s per GPU) inside a host and 400 Gbps
    InfiniBand (~50 GB/s) across hosts, with vLLM's custom small-message all-reduce (~5–10 µs) rather
    than generic NCCL. These are the numbers most sensitive to your actual fabric — treat them as a
    method, and measure yours.

---

## Part 1: Tensor Parallelism

### 1.1 The Sharding Pattern

Megatron-style TP shards every weight matrix across GPUs, arranged so that two consecutive matmuls
need only **one** collective between them.

```mermaid
flowchart LR
    X["activation<br>(B × d)"] --> W1["<b>W₁ column-parallel</b><br>each GPU holds d × (d_ff/N)<br><i>no communication</i>"]
    W1 --> ACT["GeLU / SwiGLU<br><i>elementwise — stays sharded</i>"]
    ACT --> W2["<b>W₂ row-parallel</b><br>each GPU holds (d_ff/N) × d<br>produces a partial sum"]
    W2 --> AR["<b>all-reduce</b><br>sum partial results"]
    AR --> OUT["activation<br>(B × d)"]
```

- **MLP:** $W_1$ split by columns (output dim), $W_2$ split by rows (input dim). The elementwise
  activation in between operates on already-sharded data, so no communication is needed there. One
  all-reduce after $W_2$.
- **Attention:** $Q$, $K$, $V$ projections split **by head**, the output projection split by rows.
  One all-reduce after the output projection.
- **Total: 2 all-reduces per transformer layer.**

The column-then-row pairing is the whole trick. Splitting both matrices the same way would require
a collective between them, doubling the count.

!!! warning "The GQA constraint that catches people"
    Attention is sharded **by head**, so $n_{\text{kv heads}}$ must be divisible by the TP degree.
    Llama 3 70B has 8 KV heads, so at TP=8 each GPU holds exactly one. **At TP=16, KV heads must be
    replicated** — two GPUs hold the same KV head — so per-GPU KV memory stops halving even though
    weight memory does. The concurrency benefit of TP therefore saturates at
    $\text{TP} = n_{\text{kv heads}}$, which is a genuine and frequently-missed ceiling.

### 1.2 The Communication Cost, Computed

Per all-reduce, the payload is one activation tensor: $B \times N_{\text{tokens}} \times d \times 2$
bytes. **In decode, $N_{\text{tokens}} = 1$**, so it is small — and that is precisely the problem.

For Llama 3 70B ($d = 8192$, 80 layers) at batch 32 in decode:

| Quantity | Value |
| :--- | ---: |
| Payload per all-reduce | $32 \times 8192 \times 2 = 512$ KB |
| All-reduces per decode step | $80 \times 2 = 160$ |
| Total bytes moved per step | 82 MB |
| **Time if bandwidth-limited** (450 GB/s, ring factor ~1.75) | **~0.18 ms** |
| **Time if latency-limited** (5–10 µs per collective) | **0.8–1.6 ms** |

**Decode collectives are latency-bound, not bandwidth-bound**, by roughly a factor of five. This one
observation explains most of TP's scaling behaviour:

- The latency term is proportional to **layer count**, not to payload size, so it does not shrink as
  you add GPUs — and it grows slightly, since a larger ring has more hops.
- It is why small-message optimizations matter so much in serving. vLLM ships a custom all-reduce
  for small payloads precisely because generic NCCL's latency dominates at these sizes.
- It is why prefill and decode have completely different collective profiles: a 2,048-token prefill
  chunk moves 32 MB per all-reduce and *is* bandwidth-bound, so the same TP configuration behaves
  differently in the two phases.

### 1.3 TP Scaling for Llama 3 70B

Decode step time = per-GPU bytes ÷ bandwidth + collective cost, at batch 32, 8K context:

| TP | Weights/GPU | KV/GPU | Bytes/step | Memory time | Collective | **Total** | tok/s per seq |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 141 GB | — | — | — | — | **does not fit** | — |
| 2 | 70.6 GB | 42.9 GB | 113.5 GB | — | — | **KV does not fit** (1.4 GB/GPU left) | — |
| 4 | 35.3 GB | 21.5 GB | 56.8 GB | 16.9 ms | 0.7 ms | 17.6 ms | 57 |
| **8** | **17.7 GB** | **10.7 GB** | **28.4 GB** | **8.5 ms** | **1.0 ms** | **9.5 ms** | **105** |
| 16 (1 host) | 8.8 GB | **10.7 GB** ← replicated | 19.5 GB | 5.8 ms | 1.4 ms | 7.2 ms | 139 |
| **16 (2 hosts)** | 8.8 GB | 10.7 GB | 19.5 GB | 5.8 ms | **5–8 ms** | **11–14 ms** | **71–91** |

Two conclusions to have ready:

1. **TP scaling is sublinear and decays.** TP=2 cannot even hold this workload's KV cache;
   4→8 gives 1.85×, and 8→16 within a host gives only 1.32×, because the collective term is growing while the memory term shrinks, and
   because KV heads stop dividing at TP=8.
2. **TP=16 across two hosts is *slower* than TP=8 on one.** The collective cost rises by roughly 5×
   when it leaves NVLink, and it was already the growing term. This is the single most important
   quantitative fact about serving topology, and it is why the standard rule is **TP within a host,
   something else across hosts.**

### 1.4 Why the Fabric Boundary Is So Sharp

| | NVLink 4 (intra-host) | 400 Gbps IB / RoCE (inter-host) |
| :--- | ---: | ---: |
| Bandwidth per GPU | ~450 GB/s | ~50 GB/s |
| Small-message latency | ~5–10 µs | ~25–50 µs |
| Ratio | **9× bandwidth** | **~5× latency** |

Since decode collectives are latency-bound, the 5× latency gap is the one that hurts, and it is
multiplied by 160 collectives per step. TP is not merely "less efficient" across hosts; it is
usually a net loss, which is a stronger and more useful statement.

---

## Part 2: Pipeline Parallelism

### 2.1 The Mechanism and Its Very Different Communication Profile

PP splits the model by **layers**: GPU 0 holds layers 0–39, GPU 1 holds 40–79. Communication is a
point-to-point activation hand-off at each boundary — one tensor, not a collective.

| | TP (N=8) | PP (N=2) |
| :--- | ---: | ---: |
| Communication per decode step | 160 all-reduces × 512 KB | **1 send/recv × 512 KB** |
| Communication pattern | Collective, all-to-all-ish | Point-to-point |
| Latency sensitivity | Extreme (160 round trips) | Low (1 hop) |
| Tolerates Ethernet? | No | **Yes** |

Three orders of magnitude fewer messages. **That is why PP is the dimension that crosses hosts**,
and why the LeaderWorkerSet-style orchestration question — which pods must be co-located in which
topology domain — has the answer "TP ranks together, PP stages may be apart."

### 2.2 What PP Costs: It Does Not Reduce Latency

This is the point that gets missed, and it follows directly from Note 1's arithmetic.

- With **TP=2**, both GPUs read half the weights *simultaneously*. Per-token latency:
  $70.6\ \text{GB} / 3.35\ \text{TB/s} = 21$ ms.
- With **PP=2**, the token traverses stage 0, *then* stage 1, each reading half the weights
  sequentially. Per-token latency: $21 + 21 = 42$ ms.

**TP divides per-token latency; PP does not divide it at all.** PP recovers *throughput* by keeping
both stages busy on different microbatches, but a single sequence sees the full serial path. For a
latency-sensitive deployment inside one host, TP strictly dominates.

The second cost is the pipeline bubble. With $P$ stages and $M$ in-flight microbatches:

$$
\text{bubble fraction} = \frac{P - 1}{M + P - 1}
$$

| $P$ | $M = 2$ | $M = 4$ | $M = 8$ |
| ---: | ---: | ---: | ---: |
| 2 | 33% | 20% | 11% |
| 4 | 60% | 43% | 27% |
| 8 | 78% | 64% | 47% |

Deep pipelines need many in-flight microbatches to be efficient, and each microbatch costs KV cache.
**PP=2 or 4 is practical; PP=8 in serving is usually a mistake.**

### 2.3 The Standard Topology

$$
\text{TP} = \text{GPUs per host} \qquad \text{PP} = \text{number of hosts} \qquad \text{replicas} = \text{data parallel}
$$

A 405B model in bf16 needs ~810 GB, so two 8×H100 hosts: TP=8 within each host, PP=2 across them.
The orchestration requirement this creates — a group of 16 pods that must start together, know
their rank before process start, and be co-located by topology — is exactly what
[LeaderWorkerSet](https://github.com/kubernetes-sigs/lws) exists to express, and the reason
`LWS_LEADER_ADDRESS` / `LWS_GROUP_SIZE` / `LWS_WORKER_INDEX` are injected before the container
starts rather than discovered.

---

## Part 3: Expert Parallelism

### 3.1 Why MoE Changes the Calculus

A Mixture-of-Experts layer routes each token to $k$ of $E$ experts. DeepSeek-V3 has 671B total
parameters but activates ~37B per token. The serving consequence follows directly from Note 1:
**decode step time is bytes read, and with EP a GPU reads only the experts it hosts that were
actually selected.**

The catch, and the number worth being able to produce: with $E$ experts and $k$ active per token,
the expected fraction of experts touched by a batch of $B$ tokens is

$$
1 - \left(1 - \frac{k}{E}\right)^{B}
$$

For $E = 256$, $k = 8$:

| Batch $B$ | Expected experts touched | Fraction of expert weights read |
| ---: | ---: | ---: |
| 1 | 8 | **3%** |
| 8 | 57 | 22% |
| 32 | 163 | 64% |
| 64 | 222 | **87%** |
| 256 | 256 | 100% |

**MoE's decode bandwidth advantage is enormous at small batch and largely gone by batch 64.** This
is one of the most useful and least-quoted facts about MoE serving: a MoE model behaves like a small
model at low concurrency and like a large one at high concurrency, so the throughput/latency surface
from [Note 2](02_batching.md) has a different shape entirely.

### 3.2 The Cost: All-to-All and Load Imbalance

EP's communication is an **all-to-all** dispatch of tokens to expert-hosting GPUs and a matching
combine, twice per MoE layer. Two properties make it harder than TP's all-reduce:

- **It is bursty and data-dependent.** The volume on any link depends on routing, which depends on
  the tokens. You cannot statically balance it.
- **Expert load is skewed.** Real routers concentrate traffic on a subset of experts, so the slowest
  GPU sets the step time. Auxiliary-loss-free load balancing, redundant hot experts, and
  expert-placement rebalancing all exist to fight this.

The practical consequence is that EP configurations are far more sensitive to traffic distribution
than TP configurations, and an EP deployment that benchmarks well on uniform synthetic prompts can
degrade on real traffic.

### 3.3 Data-Parallel Attention

A modern wrinkle worth knowing about, because it looks like a contradiction until you see why.
MLA models cache a single latent per token rather than per-head K and V, so there is nothing to
shard by head — TP would force every rank to hold a full copy of the KV cache, multiplying KV memory
by the TP degree.

The answer is **DP attention**: each rank handles a *different set of sequences* for the attention
block (so each holds only its own sequences' KV), while the MoE layers use expert parallelism across
the same ranks. It is the clearest example of the general principle that **the right parallel
dimension is a property of the layer, not of the model**, and both vLLM and SGLang support the
combination for DeepSeek-class models.

---

## Part 4: Choosing a Configuration

```mermaid
flowchart TD
    A["Model + SLO + hardware"] --> B{"Weights fit<br>on one GPU?"}
    B -->|yes| C{"ITL meets SLO<br>at TP=1?"}
    C -->|yes| C1["<b>TP=1, scale with replicas</b><br>lowest cost per token"]
    C -->|no| C2["<b>Raise TP until SLO is met</b><br>each step costs cost/token"]
    B -->|no| D{"Fits within<br>one host?"}
    D -->|yes| D1["<b>TP = minimum that fits</b><br>then raise only for the SLO"]
    D -->|no| E["<b>TP = GPUs per host</b><br><b>PP = hosts</b><br>never TP across hosts"]
    E --> F{"MoE model?"}
    F -->|yes| F1["<b>EP for expert layers</b><br>+ DP attention if MLA"]
    F -->|no| F2["Verify n_kv_heads % TP == 0<br>or KV stops sharding"]
```

| Configuration | When it is right | When it is a mistake |
| :--- | :--- | :--- |
| TP=1 + replicas | Model fits, SLO met | Never wrong if both hold — it is the cost floor |
| TP = minimum that fits | Model does not fit on one GPU | — |
| TP > minimum | ITL SLO demands it | Chasing throughput — replicas are cheaper and scale linearly |
| TP across hosts | Almost never | Collective cost typically exceeds the memory win |
| PP across hosts | Model exceeds one host | Inside a host, where TP is strictly better |
| PP ≥ 8 | Rarely in serving | Bubble fraction ≥ 47% even at 8 microbatches |
| EP | MoE with many experts | Dense models |

### Where This Lives

| Concern | File | Symbol |
| :--- | :--- | :--- |
| Parallel config and validation | `vllm/config.py` | `ParallelConfig` |
| Process groups, rank assignment | `vllm/distributed/parallel_state.py` | `init_distributed_environment`, `get_tp_group` |
| Sharded linear layers | `vllm/model_executor/layers/linear.py` | `ColumnParallelLinear`, `RowParallelLinear` |
| Fast small-message all-reduce | `vllm/distributed/device_communicators/custom_all_reduce.py` | `CustomAllreduce` |
| Pipeline stage partitioning | `vllm/distributed/utils.py` | `get_pp_indices` |

Reading `RowParallelLinear.forward` is the fastest way to see the all-reduce that Part 1.2 costs
out — it is literally the last line of the function.

!!! quote "Say this out loud"
    Tensor parallelism is the default for latency because decode is memory-bandwidth-bound, and TP
    divides the bytes each GPU must read — TP=8 on a 70B model cuts the per-GPU read from 141 GB to
    17.7 GB. The cost is two all-reduces per layer, 160 per decode step, each carrying only ~512 KB,
    so decode collectives are **latency**-bound rather than bandwidth-bound: about 1 ms per step on
    NVLink and five times that across hosts. That is why TP stays inside one NVLink domain — TP=16
    across two hosts is measurably slower than TP=8 on one — and why pipeline parallelism, with one
    point-to-point hand-off per stage instead of 160 collectives, is what crosses the host boundary.
    The trade is that TP divides per-token latency while PP does not: with PP the token still
    traverses every stage serially, so PP buys throughput and capacity, never latency.

---

## Common Follow-Up Questions

**1. Why is TP the default for latency-sensitive serving?**
Because decode is memory-bandwidth-bound and TP is the only dimension that divides the bytes on each
GPU's critical path. TP=8 on a 70B model cuts the per-GPU read from 141 GB to 17.7 GB, taking the
memory term from ~42 ms to ~5.3 ms. PP does not do this — the token still traverses every stage
serially, so the total bytes on the path are unchanged. Replicas do not do it either; they add
throughput at constant latency.

**2. Compute the communication cost of TP=8 for a 70B model in decode.**
Two all-reduces per layer × 80 layers = 160 per step. Each carries $B \times d \times 2$ bytes; at
batch 32 with $d = 8192$ that is 512 KB, so 82 MB per step in total. At ~450 GB/s with a ring factor
of ~1.75 the bandwidth cost is only ~0.18 ms, but at 5–10 µs of latency per collective the latency
cost is 0.8–1.6 ms. So it is latency-bound by roughly 5×, which is why the layer count matters more
than the payload and why small-message all-reduce optimizations are worth having.

**3. When does a model need multi-host serving, and what breaks at that boundary?**
When weights plus a workable KV budget exceed one host's aggregate HBM — around 640 GB for 8×H100,
so a 405B model in bf16 (~810 GB) is over the line while a 70B (141 GB) is nowhere near it. What
breaks is TP: the fabric drops from ~450 GB/s and ~5 µs to ~50 GB/s and ~25–50 µs, and since decode
collectives are latency-bound and there are 160 per step, TP across hosts is usually a net loss. The
fix is to change dimension — TP within a host, PP across hosts — and the orchestration requirement
that follows is a gang of pods with rank identity known before process start, which is exactly what
LeaderWorkerSet provides.

**4. Why not use pipeline parallelism inside a host?**
Because TP is strictly better there. TP divides per-token latency by the degree; PP leaves it
unchanged and adds a bubble of $(P-1)/(M+P-1)$, which is 20% even at PP=2 with four microbatches.
PP's only advantage is its tiny communication volume, and that advantage is irrelevant when NVLink
makes TP's collectives cheap. PP earns its place precisely when the interconnect is bad.

**5. We doubled TP from 4 to 8 and got only 1.8× — where did the rest go?**
Some of it is the collective term, which grows with the ring size while the memory term shrinks —
at TP=8 collectives are ~1 ms of a ~9.5 ms step. Some is the attention and elementwise work, which
does not shard perfectly. And if you are on Llama 3 with 8 KV heads, going past TP=8 stops dividing
KV memory at all, since KV heads must then be replicated. Verify what the collective time actually
is before assuming, using NVLink counters or a profiler; 1.8× on a 2× increase is close to expected
and not evidence of a bug.

**6. What is different about serving an MoE model?**
Weight traffic per decode step depends on how many *distinct* experts the batch touches, not on
total parameters, so a MoE model behaves like a small model at low batch and a large one at high
batch. With 256 experts and top-8, batch 1 touches 3% of the experts and batch 64 touches 87%. The
communication also changes character: expert parallelism means all-to-all dispatch and combine per
MoE layer, which is bursty and data-dependent rather than uniform, and expert load imbalance makes
the slowest GPU set the step time — so real traffic can perform much worse than uniform synthetic
prompts.

**7. Your model fits on one GPU but throughput is half of target. TP=2 or two replicas?**
Two replicas, essentially always. They double throughput linearly at the same cost per token, while
TP=2 buys perhaps 1.9× latency improvement that you did not need and costs two GPUs to serve what
one could hold — which raises cost per token. TP is the answer only when an ITL SLO is unmet at
TP=1, or when the model does not fit. Conflating "I need more throughput" with "I need more
parallelism" is the most common and most expensive configuration error in serving.

**8. Why do MLA models use data-parallel attention instead of tensor-parallel attention?**
MLA caches one shared low-rank latent per token rather than per-head K and V, so there is no head
dimension to shard. Applying TP would force every rank to hold a full copy of the KV cache,
multiplying KV memory by the TP degree and destroying the capacity advantage MLA exists to provide.
DP attention instead gives each rank a different set of *sequences*, so each holds only its own KV,
while the MoE layers use expert parallelism across the same ranks. It is the clearest illustration
that the right parallel dimension is a property of the layer, not of the model.
