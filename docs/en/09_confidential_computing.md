# Note 9: Where Confidential Computing Overhead Actually Lands

This note and the two that follow are the ones I can write from my own data. I co-owned a
hardware-to-software benchmarking pipeline for Gemini on GDC that measured TTFT, inter-token
latency, total response time, requests per minute and model loading time, plus CPU/memory/GPU
utilization at the confidential-VM and pod layers, across **CPU pinning on/off × three serving
configurations** — every run under confidential computing. CPU pinning had no measurable effect on
performance or resource usage.

A null result is only worth anything if you can defend the mechanism. Most of this note is spent
doing that honestly, **including where my working hypothesis is incomplete and what alternative
explanations have to be ruled out before the causal claim is safe.**

!!! warning "Provenance and uncertainty — read this before quoting any number here"
    Confidential-computing overhead figures are the **most version-, driver- and
    platform-dependent numbers in these notes.** Published measurements for GPU CC mode span more
    than an order of magnitude across driver generations, and they have improved substantially over
    time. Treat every number in Part 2 as an order of magnitude and a *method for reasoning*, not a
    specification. The structural argument — which phases are affected and which are not — is robust;
    the magnitudes are not.

---

## Part 1: What Confidential Computing Actually Does

```mermaid
flowchart TD
    subgraph CVM ["Confidential VM · AMD SEV-SNP or Intel TDX"]
        APP["Inference server process"]
        MEM["Guest memory<br><b>encrypted by the memory controller</b><br>AES-XTS, key in hardware<br>integrity via RMP / page tracking"]
        BB["<b>Bounce buffers</b><br>shared (unencrypted) pages<br>the only memory a device may DMA"]
    end
    subgraph HOST ["Untrusted host / hypervisor"]
        HV["Cannot read guest memory<br>Cannot read PCIe payloads"]
    end
    subgraph GPU ["GPU in CC mode · H100+"]
        HBM["HBM<br><b>isolated</b>, not accessible to host<br>compute runs on plaintext at full speed"]
        SEC["Secure session<br>SPDM key exchange<br><b>AES-GCM on all PCIe traffic</b>"]
    end
    APP --> MEM
    MEM -->|"copy"| BB
    BB -->|"DMA, encrypted"| SEC
    SEC --> HBM
    HOST -.->|"blocked"| MEM
    HOST -.->|"blocked"| HBM
```

Three mechanisms, three very different cost profiles:

| Mechanism | What it protects | Where the cost lands | Rough magnitude |
| :--- | :--- | :--- | :--- |
| **CPU memory encryption** (SEV-SNP / TDX) | Guest RAM from the host | Every host memory access; extra TLB/RMP checks | 2–8% on memory-bound CPU work; ~0–2% on compute-bound |
| **Encrypted PCIe + bounce buffers** | Data in transit CPU↔GPU | **Every host↔device transfer**: extra copy + AES-GCM | **Large** — this is the one that matters |
| **Attestation** | Establishing trust before keys are released | Startup only | Seconds, once |
| **GPU HBM isolation** | Device memory from the host | Access control, not per-access crypto | **≈ 0 in steady state** |

The last row is the crucial one and the one most people get wrong: **compute inside the GPU is not
slowed down.** HBM is protected by isolating it — the host simply cannot map it — rather than by
encrypting every access. Kernels run on plaintext data at full tensor-core and full HBM bandwidth.
So everything in Notes 1–8 about roofline, bandwidth and batching applies **unchanged** under
confidential computing.

That single fact is what makes the rest of this note's argument work.

---

## Part 2: Cost by Phase

### 2.1 The Data Crossing the PCIe Boundary, Per Phase

This is the whole analysis, and it is just accounting:

| Phase | Host → device | Device → host | Frequency |
| :--- | ---: | ---: | :--- |
| **Model load** | **Full weights: 16 GB (8B), 141 GB (70B)** | ~0 | Once per pod start |
| CUDA graph capture / warmup | Small | Small | Once |
| **Prefill** | Token IDs: $S \times 4$ bytes | ~0 | Per request |
| **Decode step** | Token IDs: $B \times 4$ bytes | Sampled tokens + logprobs | **Every step** |
| Metrics / logging | ~0 | Kilobytes | Per second |

Put numbers on the decode row, because that is where the argument lives. At batch 32:

$$
\text{host} \to \text{device per step} = 32 \times 4 = \textbf{128 bytes}
$$

$$
\text{device} \to \text{host per step} \approx 32 \times (4 + \text{logprobs}) \approx \textbf{a few hundred bytes}
$$

At a 10 ms step, that is roughly **100 KB/s across the PCIe boundary.** Even if confidential
computing degraded that path from 55 GB/s to 1 GB/s — a punishing assumption — the transfer would
consume 0.0001 ms of a 10 ms step. **Steady-state decode is off the encrypted path by five orders of
magnitude.**

Everything expensive — the 16 GB weight read, the 8.6 GB of KV traffic, all the FLOPs — happens
entirely inside HBM and never touches PCIe at all.

### 2.2 Model Loading Is the Exception, and It Is Not a Small One

The weights cross the encrypted path exactly once, and they are the largest transfer the system
ever performs:

| Model | Weight bytes | At ~55 GB/s (no CC) | At 10 GB/s | At 3 GB/s |
| :--- | ---: | ---: | ---: | ---: |
| Llama 3 8B (bf16) | 16.1 GB | 0.3 s | 1.6 s | 5.4 s |
| Llama 3 8B (FP8) | 8.0 GB | 0.15 s | 0.8 s | 2.7 s |
| Llama 3 70B (bf16) | 141 GB | 2.6 s | 14 s | 47 s |
| Gemini-class, multi-host | 500 GB+ | 9 s | 50 s | 167 s |

**The conclusion that follows structurally, independent of which column is right for your platform:
model loading time is the metric where confidential computing shows up, and it is the only one.**
It is a single large transfer over the one path CC actually taxes, while every latency and
throughput metric lives on the device side.

This is directly actionable, and it is what I would have instrumented more deeply:

| Mitigation | Effect | Cost |
| :--- | :--- | :--- |
| **Quantize weights** (FP8) | Halves the bytes crossing the boundary — and helps serving too | Small accuracy loss |
| **Fewer, larger transfers** | Amortizes per-transfer setup and bounce-buffer overhead | Load-format work |
| Local NVMe / node-local weight cache | Removes network fetch, which often dominates anyway | Storage |
| Keep pods warm; avoid cold scale-out | Sidesteps the cost entirely for steady traffic | Idle capacity, i.e. utilization ([Note 11](11_cost_modeling.md)) |
| Pre-warmed images with weights baked in | Removes the fetch, not the H2D copy | Image size |

There is a fleet-level consequence worth stating: **confidential computing makes cold starts more
expensive, which makes aggressive autoscaling less attractive, which pushes you toward higher
steady-state provisioning — and utilization is the dominant term in cost per token.** The CC
overhead that shows up on the bill is therefore not the microseconds; it is the reduced elasticity.
That is a more interesting answer than "encryption costs a few percent."

### 2.3 Attestation

Before keys are released, the CVM's SEV-SNP/TDX report and the GPU's attestation evidence are
verified against a verifier. Seconds, once, at pod start. It adds to cold-start latency alongside
weight loading and matters for exactly the same reason: not in steady state, but in how fast you can
scale out. The mechanics of wiring this into a Kubernetes deployment are the subject of my
confidential-computing-on-K8s notes rather than this one.

---

## Part 3: The CPU Pinning Null Result, Stress-Tested

### 3.1 The Hypothesis as I Stated It

> LLM decode is GPU memory-bandwidth bound; per-request host work is small (token IDs in, tokens
> out); therefore NUMA locality never lands on the critical path — unlike a data-heavy workload.

**Verdict: directionally correct, and incomplete in three ways. Two alternative explanations have to
be ruled out before the causal claim is safe, and one addition would make the result airtight.**

### 3.2 Where It Is Right

The mechanism is real, and Part 2's accounting supports it. At 3,000 output tokens/s the host does:

- **Tokenization**: microseconds to low milliseconds per request, amortized over hundreds of output
  tokens.
- **Scheduling**: the Note 2 loop is tens of microseconds per step over a few hundred requests.
- **Transfers**: ~100 KB/s, as computed above.
- **Sampling**: increasingly on-device in modern engines.

Total host work is a small fraction of a core. A NUMA remote access costs roughly 1.5–2× the latency
and gives 30–50% less bandwidth than a local one — but **a large penalty on a tiny quantity is still
tiny.** The expected effect size is well under 1% of end-to-end latency, which is below the noise
floor of almost any serving benchmark.

### 3.3 Where It Is Incomplete

**(a) It explains the performance null, not the resource-usage null.** Pinning primarily changes
*where* memory accesses land, not how much CPU is consumed. Flat CPU utilization is consistent with
the hypothesis, but it is equally consistent with pinning having no effect on placement at all. The
two are not distinguished by the data as collected.

**(b) It assumes the host is off the critical path in every phase. It is not, during model
loading.** Loading is host-memory-heavy and DMA-heavy: weights are read into host buffers, copied
into bounce buffers, and DMA'd across PCIe. NUMA locality between the source buffer, the bounce
buffer, and the GPU's PCIe root complex genuinely matters there — this is the classic case where
pinning helps. **Model loading time was measured and was also flat**, which is a *stronger* result
than the hypothesis predicts and demands its own explanation. The likely one is that load time was
dominated by fetching weights from storage or network rather than by the host-memory path — which is
checkable, and which I did not check.

**(c) It does not address the contention precondition.** CPU pinning helps when the scheduler would
otherwise migrate threads across sockets or co-schedule noisy neighbours. **On a dedicated node with
an otherwise idle host, pinning has nothing to fix, regardless of any LLM-specific reasoning.** If
the benchmark ran on dedicated nodes — which it almost certainly did — this alone is a sufficient
explanation, and it is *not* a statement about LLM workloads at all. Offering the LLM-specific
mechanism without acknowledging this simpler one is the weakest point in the argument, and an
interviewer who works on cluster infrastructure will find it immediately.

### 3.4 Alternative Explanations That Must Be Excluded

These are the ones that would invalidate the causal claim entirely, ordered by how likely they are:

| # | Alternative | Why it is plausible | How to exclude it |
| :--- | :--- | :--- | :--- |
| **1** | **Pinning never took effect** | In a confidential VM the guest pins to *virtual* CPUs. Whether vCPUs are stably mapped to physical cores is a hypervisor property the guest cannot observe or control, and many CVM configurations neither expose nor honour guest topology | Inside the CVM: `lscpu`, `numactl -H`, `taskset -pc <pid>`. Confirm the pinned thread's actual core over time via `/proc/<pid>/task/*/stat` field 39 |
| **2** | **The VM was already confined to one NUMA node** | If the CVM's vCPUs and memory were allocated within a single socket by machine shape or host allocator, "pinning on" and "pinning off" are the *same configuration* — there is no independent variable | `numactl -H` node count inside the guest; if it reports 1 node, the experiment had no treatment |
| **3** | **Saturation masking** | If the GPU was saturated in every run, host-side differences are absorbed by queueing and invisible end to end | Repeat at low offered load, where host overhead is a larger fraction; or instrument host-side components directly |
| **4** | **Insufficient resolution** | If run-to-run variance was ±5% and the true effect is ~0.5%, no experiment of that size could detect it | Report a confidence interval. "No effect beyond ±2% at 95% confidence" is a far stronger claim than "no effect" |

Alternatives 1 and 2 are specific to confidential VMs and are, in my judgement, the most likely
confounders — which is itself an interesting observation: **confidential computing weakens the
guest's ability to reason about physical placement, so guest-level placement tuning becomes harder
to validate, not just less effective.**

### 3.5 The One Addition That Would Make It Airtight: A Positive Control

If I could add one thing to the harness, it would be this, and it is the single most useful sentence
in this note:

> **Run a workload on the same VMs that is *known* to be NUMA-sensitive, and show that pinning helps
> it.**

A STREAM-style memory bandwidth benchmark, a multi-threaded compression job, or `sysbench memory`
pinned versus unpinned. If pinning improves that by the expected 20–40% while doing nothing for LLM
serving, the null result becomes a **finding**: the mechanism was demonstrably available and this
workload demonstrably did not use it. Without a positive control, "no effect" is indistinguishable
from "the knob was broken" — which is exactly alternatives 1 and 2 above.

This is the difference between a null result and a negative result, and it is the thing I would say
first if asked to defend it.

### 3.6 Where Pinning *Would* Show Up

Naming the conditions under which the effect would appear is what demonstrates the mechanism is
understood rather than merely asserted:

| Condition | Why host locality starts to matter |
| :--- | :--- |
| **Very high RPM with tiny prompts and outputs** | Per-request host overhead becomes a large fraction of a short request |
| **Model loading** | Large host-memory and DMA traffic — the classic NUMA-sensitive pattern |
| **Co-tenanted nodes** | Pinning's actual job is isolation from noisy neighbours, not NUMA locality per se |
| **CPU-offloaded KV cache** | Now KV traffic crosses PCIe and host memory every step — the entire premise inverts |
| **Guided decoding / grammar-constrained output** | Grammar compilation and mask construction are genuinely CPU-heavy per step |
| **Host-mediated multi-GPU communication** | Without NVLink, collectives traverse host memory and PCIe |
| **Very long prompts with an expensive tokenizer** | Tokenization stops being negligible |

Note that the second row is the one my own benchmark actually measured, which is why "the model
loading result deserves its own investigation" is the honest conclusion rather than "pinning does
nothing."

!!! quote "Say this out loud"
    Confidential computing taxes exactly one path: host-to-device transfer, where bounce buffers plus
    AES-GCM sit between guest memory and the GPU. Compute inside the GPU is unaffected, because HBM
    is protected by isolation rather than by encrypting every access — so all the roofline reasoning
    still holds. In steady-state decode, host↔device traffic is a few hundred bytes per step, about
    100 KB/s, while the 16 GB weight read and the KV traffic never leave HBM — so decode is off the
    encrypted path by five orders of magnitude. The one large transfer is loading the weights, and
    that is where CC shows up: seconds to tens of seconds depending on the model. So my CPU-pinning
    null result is consistent with the mechanism — per-request host work is tiny, so NUMA locality
    never reaches the critical path — but I would not claim that without two checks I did not run:
    that pinning actually took effect on physical cores inside the CVM, and a positive control
    showing pinning helps a NUMA-sensitive workload on the same machines. Without those, "no effect"
    and "the knob was broken" look identical.

---

## Common Follow-Up Questions

**1. Where does confidential computing overhead land in an inference pipeline?**
On the host↔device path, and essentially nowhere else. Three mechanisms: CPU memory encryption
(2–8% on memory-bound host work, and LLM serving's host work is tiny), encrypted PCIe with bounce
buffers (every transfer pays an extra copy plus AES-GCM), and one-time attestation at startup. GPU
compute is unaffected because HBM is protected by isolation, not per-access encryption, so kernels
run at full speed. Since steady-state decode moves only a few hundred bytes per step across PCIe,
the only place the tax is visible is model loading, which is the one large transfer.

**2. Defend your CPU pinning null result.**
The mechanism is that decode's critical path is entirely on-device: per step the host handles a few
hundred bytes of token IDs plus scheduling, so a NUMA remote access penalty of 1.5–2× applies to a
quantity too small to measure. But I would flag two things before claiming causation. First, on
dedicated nodes with no CPU contention, pinning has nothing to fix regardless of workload — a
simpler explanation that does not require any LLM-specific reasoning. Second, in a confidential VM
the guest pins to virtual CPUs, and vCPU-to-physical mapping is a hypervisor property the guest
cannot verify, so the treatment may never have been applied. The fix for both is a positive control:
show pinning helps a NUMA-sensitive benchmark on the same VMs. Without it, a null result and a broken
knob are indistinguishable.

**3. Why is steady-state decode largely unaffected but model loading is not?**
Because they use the encrypted path completely differently. Model loading pushes the entire weight
tensor across PCIe once — 16 GB for an 8B model, 141 GB for a 70B — and that path is where bounce
buffers and AES-GCM live. Decode pushes token IDs: 128 bytes for a batch of 32, roughly 100 KB/s,
while the 16 GB weight read and the KV traffic stay inside HBM where there is no per-access
encryption. It is a ratio of about $10^5$, which is why the same overhead is dominant in one phase
and unmeasurable in the other.

**4. How would you reduce confidential-computing overhead for a large model?**
Attack the one transfer that matters. Quantize the weights, which halves the bytes crossing the
boundary and helps serving as well. Use fewer, larger transfers to amortize per-transfer setup.
Cache weights node-locally so the fetch is not also on the path. And at the fleet level, keep pods
warm — the real cost of expensive cold starts is that it discourages aggressive autoscaling, and
utilization is the dominant term in cost per token, so CC's true bill shows up as reduced elasticity
rather than as microseconds.

**5. Does confidential computing change any of the roofline reasoning in these notes?**
No, and that is the useful part. HBM is protected by isolation rather than by encrypting each
access, so bandwidth, FLOPs, KV cache arithmetic and batching behaviour are all unchanged. Every
number in Notes 1–8 applies. What changes is the cost of *entering and leaving* the device, which
affects startup, any host-offloaded KV cache, and host-mediated collectives — none of which are on
the steady-state decode path in a normal single-node deployment.

**6. What would you add to the benchmark harness if you ran it again?**
Four things, in order. A positive control for every host-side treatment, so a null result is
attributable. Achieved batch size and queue depth per step, so configuration axes can be shown to
have actually engaged ([Note 2 §5.1](02_batching.md)). Confidence intervals rather than point
estimates, so "no effect" becomes "no effect beyond ±2%." And a phase breakdown of model loading —
storage fetch versus host copy versus H2D transfer — since that is the one metric confidential
computing genuinely moves and I could not attribute it.

**7. Would CPU pinning matter if you offloaded the KV cache to host memory?**
Yes, and this is the cleanest inversion of the argument. CPU KV offload puts KV traffic on exactly
the path CC taxes and NUMA governs: gigabytes per second crossing PCIe and host memory every step,
instead of a few hundred bytes. NUMA locality between the KV buffers and the GPU's root complex
would become first-order, and the encrypted-transfer cost would move from startup-only to
steady-state. It is the one configuration in which I would expect both my null result and my "CC is
free in steady state" claim to reverse.

**8. Is confidential computing worth its cost for LLM serving?**
For steady-state serving the performance cost is close to zero, so the question is really about
cold-start latency and operational complexity rather than throughput. That reframing is the answer:
budget for slower pod starts and less elastic autoscaling, quantize to shrink the one large
transfer, and keep capacity warm. Given that inference over sensitive data is exactly the workload
regulatory pressure targets, and that the steady-state tax is unmeasurable, the trade is usually
favourable — but it should be argued on elasticity and cold starts, not on tokens per second.
