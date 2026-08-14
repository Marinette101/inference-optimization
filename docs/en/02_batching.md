# Note 2: Batching — The Throughput/Latency Surface

[Note 1](01_prefill_vs_decode.md) established that decode wastes ~89% of an H100's arithmetic at
batch 32. Batching is the first and cheapest way to spend that inventory: run more sequences through
the same weight read. This note is about how much that buys, what it costs, and why the modern
answer — **schedule on a token budget, not on a phase** — makes chunked prefill fall out for free.

Covered here: **static → dynamic → continuous batching and the waste each removes**, **the
throughput/latency surface computed for a real model**, **head-of-line blocking quantified**,
**chunked prefill**, **vLLM's V1 scheduler loop read line by line**, and **what my own three-config
benchmark grid was actually sampling — including the most likely reason it showed less than
expected**.

!!! info "Provenance"
    Scheduler description follows the vLLM **V1** engine, v0.9–v0.10 layout. Defaults such as
    `max_num_batched_tokens` have changed several times across releases; the mechanism is stable,
    the numbers are not. Check `vllm serve --help` on the version you are running.

---

## Part 1: Three Generations of Batching

### 1.1 Static Batching and the Ragged-Completion Problem

The naive approach: collect $B$ requests, run them together until *all* have emitted EOS, return
the batch, collect the next one. It is what any framework does by default, and it wastes the GPU in
proportion to how much output lengths vary.

Take eight concurrent chat requests with realistic output lengths:

| Request | Output tokens |
| :--- | ---: |
| A | 50 |
| B | 100 |
| C | 150 |
| D | 200 |
| E | 400 |
| F | 600 |
| G | 800 |
| H | 1,000 |
| **Total useful** | **3,300** |

A static batch runs for $\max = 1{,}000$ steps at batch width 8, i.e. **8,000 sequence-steps** of
capacity for 3,300 tokens of output. **59% of the batch slots compute padding.** And the waste grows
with $B$, because the maximum of $B$ samples grows while the mean does not: for output lengths that
are roughly geometric with mean $L$, $\mathbb{E}[\max] \approx L \ln B$, so utilization decays like
$1/\ln B$. Static batching gets *worse* as you scale it, which is a genuinely counterintuitive
property worth being able to state.

There is a second, worse cost: a request arriving 1 ms after the batch starts waits for the whole
batch to finish. TTFT inherits the *slowest* request's total generation time.

### 1.2 Continuous (In-Flight) Batching

The fix, introduced by [Orca (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu)
and now universal, is **iteration-level scheduling**: the batch is re-formed before every forward
pass. A sequence that emits EOS leaves the batch immediately and its slot is refilled from the
queue in the *next step*, not the next batch.

```mermaid
flowchart TD
    subgraph SB ["Static batching · 8 slots"]
        S1["A ▓▓░░░░░░░░ done, slot idle 950 steps"]
        S2["H ▓▓▓▓▓▓▓▓▓▓ 1000 steps"]
        S3["<b>59% of slot-steps wasted</b>"]
    end
    subgraph CB ["Continuous batching · 8 slots"]
        C1["A ▓▓ → I ▓▓▓▓ → M ▓▓▓▓"]
        C2["H ▓▓▓▓▓▓▓▓▓▓"]
        C3["<b>slot refilled the step after EOS</b>"]
    end
    SB -->|"iteration-level scheduling"| CB
```

The gain is entirely a utilization gain — the step time for a given batch width is unchanged. Orca
reported ~36× latency improvement at fixed throughput against FasterTransformer; vLLM reported a
further 2–4× over Orca, attributable mostly to PagedAttention letting it *hold* more sequences
([Note 3](03_kv_cache.md)). The honest summary: **continuous batching removes the waste; paged KV
raises the ceiling.** They are different mechanisms solving different halves.

### 1.3 What Continuous Batching Still Does Not Solve

Once the batch is re-formed every step, one problem remains: **prefill and decode still contend for
the same step.** Admitting a 8,000-token prefill means that step does 8,000 tokens of compute
instead of $B$ tokens, and every decoding sequence in the batch waits for it. That is head-of-line
blocking, and it is what Part 3 quantifies and chunked prefill addresses.

---

## Part 2: The Throughput/Latency Surface, Computed

### 2.1 The Model

From Note 1, with realistic 70% memory-bandwidth utilization:

$$
T_{\text{step}}(B, S) = \frac{P w + B \cdot S \cdot \text{KV}_{\text{tok}}}{0.7\,\beta}
\qquad
\text{Throughput} = \frac{B}{T_{\text{step}}}
\qquad
\text{ITL} = T_{\text{step}}
$$

For **Llama 3 8B on one H100** ($Pw = 16.1$ GB, $\text{KV}_{\text{tok}} = 128$ KiB,
$0.7\beta = 2.35$ TB/s), at a fixed context of $S = 2{,}048$:

| $B$ | KV bytes/step | Total bytes/step | **ITL (ms)** | **Throughput (tok/s)** | Feasible? |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 0.27 GB | 16.3 GB | **6.96** | **144** | ✓ |
| 2 | 0.54 GB | 16.6 GB | 7.08 | 283 | ✓ |
| 4 | 1.07 GB | 17.1 GB | 7.31 | 547 | ✓ |
| 8 | 2.15 GB | 18.2 GB | 7.77 | 1,030 | ✓ |
| 16 | 4.29 GB | 20.4 GB | 8.68 | 1,843 | ✓ |
| 32 | 8.59 GB | 24.7 GB | **10.51** | **3,044** | ✓ |
| 64 | 17.2 GB | 33.2 GB | 14.17 | 4,516 | ✓ |
| 128 | 34.4 GB | 50.4 GB | 21.50 | 5,953 | ✓ |
| 202 | 54.2 GB | 70.3 GB | 29.96 | 6,720 | **KV budget exhausted** |
| 256 | 68.7 GB | 84.8 GB | 36.15 | 7,082 | ✗ — needs 69 GB of KV, only ~54 GB available |

Three things to read off this table, all of which are the answer to a common interview question:

1. **Throughput rises 47× while ITL rises only 5.2×** going from $B=1$ to $B=128$. That asymmetry
   is the entire case for batching, and its cause is Principle 2: the 16.1 GB weight term is paid
   once per step no matter how wide the batch.
2. **The curve is concave and flattens.** Doubling from 64 to 128 buys 32% more throughput; from
   128 to 256 would buy 19%. Once the KV term dominates the weight term (at $B \approx 60$ here,
   per Note 1 §4.2), each additional sequence brings its own bytes and batching stops being free.
3. **The ceiling is capacity, not the curve.** On a single 80 GB H100 you run out of KV blocks at
   $B \approx 202$ before you reach the flat part. **The batch size you can actually run is a KV
   cache question, not a scheduler question** — which is why [Note 3](03_kv_cache.md) exists.

### 2.2 The Same Surface, Sliced by Context Length

Hold $B = 32$ and vary $S$, for the same model and GPU:

| Context $S$ | KV/seq | KV bytes/step | ITL (ms) | Throughput (tok/s) | Max feasible $B$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 MiB | 2.1 GB | 7.75 | 4,127 | 811 (`max_num_seqs` usually binds first) |
| 2,048 | 256 MiB | 8.6 GB | 10.51 | 3,044 | 202 |
| 8,192 | 1 GiB | 34.4 GB | 21.5 | 1,488 | 50 |
| 32,768 | 4 GiB | 137 GB | — | — | **12** |
| 131,072 | 16 GiB | — | — | — | **3** |

At 32K context, batch 32 does not fit at all — 137 GB of KV against a ~54 GB budget. **The context
window is not a latency knob; it is a concurrency knob**, and it moves concurrency by a factor
equal to the length ratio. Quadrupling context divides achievable batch by four, which divides
throughput by roughly four, which multiplies cost per token by roughly four
([Note 11](11_cost_modeling.md)).

### 2.3 What This Looks Like as a Load Curve

Real serving benchmarks sweep *request rate*, not batch size, and the surface above turns into the
familiar hockey stick:

```mermaid
flowchart LR
    A["Low rate<br>B settles small<br>ITL ≈ floor<br>TTFT ≈ prefill time"] --> B["Knee<br>B rises to fill capacity<br>ITL climbing<br>TTFT still low"]
    B --> C["Saturation<br>B pinned at max_num_seqs<br>or KV budget<br>throughput flat"]
    C --> D["Overload<br>queue grows unboundedly<br><b>TTFT → ∞</b><br>ITL flat, preemptions rise"]
```

The diagnostic value is in the last two boxes: **past saturation, throughput stops rising and TTFT
absorbs all additional load, while ITL stays roughly flat.** So "TTFT is climbing but ITL is stable"
is not a mystery — it is the signature of a saturated server, and the fix is capacity or admission
control, not kernel tuning. This is the first branch of [Note 4](04_diagnostic_playbook.md)'s tree.

---

## Part 3: Head-of-Line Blocking, Quantified

### 3.1 The Cost of One Unchunked Prefill

Take a server steadily decoding 32 sequences of an 8B model at ITL 10.5 ms. A request arrives with
an 8,192-token prompt. Its prefill costs

$$
2 \times 8.03\text{e}9 \times 8192 = 1.32 \times 10^{14}\ \text{FLOPs}
$$

At a realistic 50% MFU on an H100, that is **267 ms in a single forward pass**.

| | Without chunking | With 512-token chunks |
| :--- | :--- | :--- |
| Steps the prefill occupies | 1 | 16 |
| Added time per affected step | +267 ms | +17 ms |
| ITL seen by the other 32 sequences | **10.5 ms → 277 ms** (26×) | 10.5 ms → 27 ms (2.6×), for 16 steps |
| p99 ITL impact | One catastrophic outlier | A visible but bounded plateau |
| TTFT of the arriving request | 267 ms | ~290 ms (slightly worse — it now waits between chunks) |

That row-by-row comparison *is* the argument for chunked prefill, and note the last row: **TTFT gets
slightly worse.** Chunked prefill is not free; it trades a small, uniform TTFT regression for the
elimination of ITL outliers. If your SLO is "p99 TTFT under 500 ms" and you do not care about ITL
jitter, chunked prefill is the wrong choice — which is exactly the kind of nuance that separates
having a causal model from reciting a feature list.

### 3.2 Why It Is Nearly Free in Compute Terms

Splitting a prefill into chunks does not increase FLOPs for the weight matrices, and increases
attention FLOPs only slightly: each chunk must attend to all previously computed positions, which
is the same total work as one pass, plus a small amount of redundant KV re-reading at chunk
boundaries. The real cost is that **each chunk is a smaller GEMM**. A 512-token chunk has arithmetic
intensity 512 — still above the 295 ridge point, so still compute-bound, but with worse GEMM shapes
and more per-step overhead. Below ~256 tokens per chunk you fall under the ridge point and the
prefill itself becomes memory-bound, which is a real and avoidable regression.

**Rule of thumb: keep the chunk at or above ~512 tokens.** That is the derivation behind a default
that is otherwise arbitrary-looking.

---

## Part 4: The Scheduler, in Code

### 4.1 The Central Design Decision of vLLM V1

V0 had explicit prefill and decode phases, and chunked prefill was a mode you enabled. **V1 removed
the distinction entirely.** Every request carries `num_computed_tokens` and `num_tokens`; the
scheduler's only job each iteration is to distribute a **token budget** across requests. A decode is
simply a request that needs one more token. A prefill chunk is a request that needs many more.

The consequence is worth stating explicitly because it is elegant and interviewers like it:
**chunked prefill is not a feature in V1 — it is what scheduling on a token budget does by
construction.**

### 4.2 The Loop

In `vllm/v1/core/sched/scheduler.py`, `Scheduler.schedule()`, the shape is:

```python
# Paraphrased from vllm/v1/core/sched/scheduler.py — Scheduler.schedule()
token_budget = self.max_num_batched_tokens

# Phase A: RUNNING requests get first claim on the budget.
while req_index < len(self.running):
    request = self.running[req_index]
    num_new_tokens = min(request.num_tokens - request.num_computed_tokens,
                         token_budget)
    # Try to grow this request's KV allocation by num_new_tokens.
    while True:
        new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens)
        if new_blocks is not None:
            break
        # Out of KV blocks: evict the lowest-priority running request.
        preempted = self.running.pop()          # LIFO: newest arrival first
        self.kv_cache_manager.free(preempted)
        preempted.status = RequestStatus.PREEMPTED
        self.waiting.appendleft(preempted)
    token_budget -= num_new_tokens
    req_index += 1

# Phase B: WAITING requests fill whatever budget remains.
while self.waiting and token_budget > 0 and len(self.running) < self.max_num_seqs:
    request = self.waiting[0]
    computed_blocks, num_computed = self.kv_cache_manager.get_computed_blocks(request)  # prefix cache
    num_new_tokens = min(request.num_tokens - num_computed, token_budget)
    if self.kv_cache_manager.allocate_slots(request, num_new_tokens) is None:
        break                                   # no capacity; stop admitting
    self.waiting.popleft()
    self.running.append(request)
    token_budget -= num_new_tokens
```

Five behaviours to extract from that, each of which is a question you might be asked:

| Behaviour | Where | Why it matters |
| :--- | :--- | :--- |
| **Running before waiting** | Phase A precedes Phase B | Work in flight is never starved by new arrivals; this is what makes ITL stable and TTFT the variable that absorbs overload |
| **Preemption is LIFO** | `self.running.pop()` | The newest request is evicted, so old requests make progress. Avoids the livelock where everyone is preempted equally |
| **Preemption recomputes** | Freed blocks, `PREEMPTED` status | V1 discards KV and re-prefills on resume rather than swapping to host. Recompute is compute-bound and cheap; swapping 2.7 GB over PCIe is not |
| **Prefix cache hit shrinks the prefill** | `get_computed_blocks` in Phase B | A cached prefix reduces `num_new_tokens` directly, so TTFT falls proportionally ([Note 3](03_kv_cache.md)) |
| **Two independent caps** | `max_num_batched_tokens`, `max_num_seqs` | The first bounds work per step (ITL); the second bounds concurrency (memory). Confusing them is a common tuning error |

### 4.3 The Knobs and What They Actually Do

| Flag | Bounds | Raise it to | Lower it to |
| :--- | :--- | :--- | :--- |
| `--max-num-batched-tokens` | Tokens processed per step | Improve TTFT and prefill throughput | Reduce ITL spikes; smooth p99 |
| `--max-num-seqs` | Sequences resident in the batch | Improve throughput | Reduce ITL and KV pressure |
| `--gpu-memory-utilization` | Fraction of HBM given to weights + KV | Raise concurrency ceiling | Leave headroom for activation spikes / CUDA graphs |
| `--max-model-len` | Per-request context cap | Serve longer prompts | Bound worst-case per-request KV |
| `--enable-prefix-caching` | — | Share KV across common prefixes | (on by default in V1) |
| `--long-prefill-token-threshold` | When a prefill counts as "long" | — | Isolate long prefills from the latency-critical path |

!!! warning "The knob that does less than people expect"
    `--max-model-len` does **not** size the KV cache pool. In vLLM the pool is
    `gpu_memory_utilization × HBM − weights − activation reserve`, computed once at startup and
    independent of `max_model_len`. Lowering `max_model_len` from 32K to 8K does not free memory and
    does not raise concurrency; it only rejects longer requests and changes some profiling
    heuristics. This matters directly for reading a benchmark grid — see Part 5.

---

## Part 5: Reading My Own Benchmark Grid Against This Surface

My Gemini-on-GDC benchmark measured TTFT, inter-token latency, total response time, requests per
minute and model loading time, plus CPU/memory/GPU utilization at the confidential-VM and pod
layers, across **CPU pinning on/off × three serving configurations differing in batch size and
context window**, all under confidential computing.

### 5.1 What Curve Was I Sampling?

The three configurations are three points on the surface in Part 2 — but which points depends
entirely on the load generator, and that is the part worth being precise about.

| Config axis | What it moves on the surface | Observable only if… |
| :--- | :--- | :--- |
| **Batch size** (`max_num_seqs`-equivalent) | The concurrency *ceiling*, i.e. how far right you can travel on the §2.1 curve | …offered load was high enough to reach the old ceiling. Below it, the knob is inert |
| **Context window** (`max_model_len`-equivalent) | The per-request KV *cap*, and — only in engines that size the pool from it — the concurrency ceiling | …requests actually used the longer context. Short prompts under a 32K cap consume 2K of KV, not 32K |

**The most likely reason a config sweep under-delivers is that both knobs are ceilings, and the
load never reached the ceiling.** If the client ran at fixed concurrency 16 and the three configs
set maximum batch to 32, 64 and 128, all three runs executed at batch 16 — three measurements of
the same point. The batch size that matters is the *achieved* one, not the *configured* one.

The metric that settles this in one look is the running-batch gauge — `vllm:num_requests_running`
and `vllm:num_requests_waiting` in vLLM, or the engine's equivalent. If `num_requests_waiting` was
persistently zero, the server was never saturated and no configuration difference could have shown
up in throughput.

### 5.2 What I Should Have Expected to See

Given saturation, the shapes predicted by Parts 2 and 3 are:

| Metric | Expected shape vs. batch-size config | Expected shape vs. context-window config |
| :--- | :--- | :--- |
| **ITL** | Rises smoothly and slightly superlinearly; roughly $\propto (Pw + B S \text{KV}) $ | Rises linearly in the context *actually used*, not the context configured |
| **TTFT** | Flat until saturation, then a cliff as queueing dominates | Rises quadratically once $S > P/(n_L d)$; below that, linearly |
| **RPM / throughput** | Concave, saturating; large gains early, diminishing past the KV/weight crossover | Falls roughly as $1/S$ because achievable concurrency does |
| **Total response time** | $\text{TTFT} + (N_{\text{out}}-1)\,\text{ITL}$, so decode-dominated for long outputs | Same decomposition |
| **GPU utilization (`nvidia-smi`)** | Near-100% and **uninformative** at every configuration | Same |
| **Model loading time** | Independent of all of these | Independent — but the one metric confidential computing *does* move ([Note 9](09_confidential_computing.md)) |

The GPU-utilization row is worth flagging as a lesson: `nvidia-smi` utilization reports whether a
kernel was resident, not whether the tensor cores or the memory system were busy. In a decode-bound
server it reads ~100% at batch 1 and at batch 128 alike. **The utilization signal that would have
been diagnostic is MBU** — bytes the model must read per step ÷ step time ÷ peak bandwidth — which
requires knowing weight bytes and KV bytes, i.e. requires exactly the model in Note 1.

### 5.3 What I Would Add to the Grid If I Ran It Again

1. **Sweep offered load, not just configuration.** The surface is two-dimensional; three
   configurations at one load level sample one line through it.
2. **Log achieved batch and queue depth per step.** Without them, a null result is
   uninterpretable — you cannot distinguish "the knob does nothing" from "the knob was never
   engaged."
3. **Report p50/p95/p99 for ITL, not the mean.** Head-of-line blocking (Part 3) shows up almost
   entirely in the tail; a mean ITL can hide a 26× outlier on every long prompt.
4. **Record preemption counts.** A rising preemption counter is the unambiguous signature of the KV
   ceiling, and it converts "throughput plateaued" into "throughput plateaued *because of capacity*."
5. **Fix prompt and output length distributions across configs.** Otherwise the context-window axis
   confounds with the traffic mix, and the ITL differences are not attributable.

!!! quote "Say this out loud"
    Batching works because the weight read is amortized: going from batch 1 to 128 on an 8B model
    multiplies throughput by ~47 while multiplying ITL by only ~5. It stops working when per-sequence
    KV traffic overtakes the fixed weight traffic — around batch 60 at 2K context, batch 15 at 8K —
    and it is capped before that by KV capacity, not by the scheduler. Continuous batching removes
    the ragged-completion waste; chunked prefill removes the head-of-line blocking that continuous
    batching leaves behind, converting one 267 ms ITL spike into sixteen 17 ms ones at the cost of a
    small TTFT regression. In vLLM V1 both fall out of a single design decision: schedule against a
    token budget rather than against a phase.

---

## Common Follow-Up Questions

**1. If larger batches are so good for throughput, why not set `max_num_seqs` to 1024?**
Three reasons, in order of how quickly they bite. First, KV capacity: at 2K context on an 80 GB
H100, an 8B model runs out of blocks around batch 202, and past that the scheduler preempts, which
converts throughput into TTFT variance. Second, ITL: the §2.1 table shows ITL rising from 7 ms to
36 ms across the range, and most serving SLOs cap ITL. Third, diminishing returns: past the KV/weight
crossover each new sequence brings its own bandwidth cost, so throughput is concave and the last
doubling buys under 20%.

**2. Chunked prefill improves ITL. Why is it not on unconditionally, and what does it cost?**
It costs a little TTFT — the prefill is now spread across more steps, so it completes slightly
later — and it costs GEMM efficiency if the chunk is small. Under ~256 tokens per chunk you drop
below the arithmetic-intensity ridge point and the prefill itself becomes memory-bound. On a
deployment with a strict TTFT SLO, no ITL SLO, and mostly short prompts, plain scheduling is
defensible. In vLLM V1 the mechanism is unconditional because it is inherent to token-budget
scheduling; what you tune is the budget.

**3. What happens when the KV cache runs out mid-generation?**
The scheduler preempts. In vLLM V1 the evicted request's blocks are freed and its tokens are
recomputed when it resumes, LIFO by arrival so that older requests still make progress. The cost is
one extra prefill of everything generated so far, which is why a preemption storm shows up as a TTFT
cliff and a throughput plateau simultaneously. The alternative — swapping KV to host memory — was
used in V0 and is usually worse: 2.7 GB over PCIe at ~25 GB/s effective is ~110 ms, versus
recomputing that prefill at compute-bound rates.

**4. My throughput plateaued but GPU utilization reads 100%. What is happening?**
`nvidia-smi` utilization means "a kernel was resident during the sampling window," which is true in
a decode loop at any batch size. It is not a saturation signal. Check three things instead: MBU
(60–80% is healthy), `vllm:num_requests_waiting` (nonzero means you are demand-limited at the
scheduler, not the kernel), and `vllm:num_preemptions_total` (nonzero means you are KV-capacity
limited). Those three distinguish the three plateaus that all look identical in `nvidia-smi`.

**5. Why does vLLM prefer to recompute a preempted request rather than swap its KV to host memory?**
Because recomputation is compute-bound and the GPU has compute to spare, whereas swapping is
PCIe-bandwidth-bound and PCIe is 30–100× slower than HBM. Recomputing an 8K prefill for an 8B model
is ~130 ms of otherwise-idle FLOPs; moving its 1 GiB of KV over PCIe Gen5 at realistic rates is
~40 ms *each way* plus the allocation churn, and it consumes host bandwidth that the CPU needs. The
asymmetry gets even stronger under confidential computing, where host↔device transfers are encrypted
([Note 9](09_confidential_computing.md)).

**6. Two deployments have identical hardware and model. One has ITL 12 ms, the other 30 ms. Name
three causes.**
(a) Different achieved batch size — 30 ms is roughly what batch 128 predicts, 12 ms is roughly batch
16, so check `num_requests_running` before anything else. (b) Different context lengths in flight —
KV traffic scales with $B \times S$, so the same batch at 8K instead of 2K quadruples the KV term.
(c) An unchunked long prefill landing in the batch, inflating p99 while p50 stays at 12 ms — which
is why the mean is the wrong statistic to compare here.

**7. Does increasing tensor parallelism let you increase batch size?**
Yes, twice over, and for two distinct reasons that are worth separating. TP=8 divides the weight
memory per GPU by 8, freeing capacity for KV blocks and raising the concurrency ceiling. It also
divides per-step bytes by 8, lowering ITL and giving you latency headroom to spend on a wider batch.
The cost is aggregate: 8 GPUs serving what one could hold means cost per token rises unless the
extra throughput more than compensates, which it usually does not below the point where the model
no longer fits ([Note 11](11_cost_modeling.md)).

**8. A config sweep over `max_num_seqs` shows no difference in any metric. What is your first
hypothesis?**
That the offered load never reached the *old* ceiling, so all three configurations ran at the same
achieved batch size. `max_num_seqs` is an upper bound, not a target. Confirm by plotting
`vllm:num_requests_running` — if it sat well below the smallest configured limit and
`num_requests_waiting` was zero, the knob was never engaged and the null result says nothing about
batching. The second hypothesis is that the KV budget, not `max_num_seqs`, was the binding
constraint in all three runs, in which case raising the sequence cap cannot help by construction.
