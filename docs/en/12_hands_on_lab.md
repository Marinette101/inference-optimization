# Note 12: The Hands-On Lab

Reading builds vocabulary; measuring builds intuition. This note is a runnable procedure that
reproduces, on one rented GPU, every curve claimed in Notes 1–3 — and, more usefully, gives you a
*prediction* for each measurement before you take it, so that a disagreement is informative rather
than confusing.

**The point is not to produce a benchmark suite.** It is to see the shapes with your own eyes and to
find out where the simple model in these notes is wrong, because knowing that is worth more in an
interview than any number.

Result tables below are left with `___` placeholders. Fill them in as you go.

---

## Part 0: Setup

### 0.1 Choosing a Machine

| Option | GPU | Model | Rough cost | Why |
| :--- | :--- | :--- | ---: | :--- |
| **A (recommended)** | 1× L4 / A10G / RTX 4090, 24 GB | Llama 3.2 1B or Qwen2.5-1.5B | \$0.4–1.0/hr | Everything in Labs 1–4 shows up; total spend under \$10 |
| B | 1× A100-80 or H100 | Llama 3.1 8B | \$2–4/hr | Numbers match the worked examples in Notes 1–3 exactly |
| C | 1× H100 | Llama 3.1 8B **FP8** | \$3–4/hr | Adds Lab 5 meaningfully |

Option A is enough. The curves are the same shape at every scale — that is the point of
[Principle 1](index.md).

### 0.2 Install and Serve

```bash
python -m venv venv && source venv/bin/activate
pip install vllm                      # pin a version and record it
pip list | grep -E '^(vllm|torch) ' > lab_versions.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > lab_hardware.txt

export MODEL=meta-llama/Llama-3.2-1B-Instruct      # or your choice

vllm serve $MODEL \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --disable-log-requests
```

Record the KV budget the engine reports at startup — it prints something like
`GPU KV cache size: ... tokens`. **That number is the ground truth for Lab 2**, and comparing it
against your own arithmetic is the first checkpoint.

### 0.3 The Prediction Worksheet

Run this **before** any measurement. Predicting first is the entire method.

```python
# predict.py — fill in your model and GPU, run before measuring.
P          = 1.24e9      # parameters
LAYERS     = 16
KV_HEADS   = 8
HEAD_DIM   = 64
W_BYTES    = 2           # 2 = bf16, 1 = fp8
KV_BYTES   = 2           # kv-cache-dtype element size
HBM_GB     = 24.0
BW_TBS     = 0.300       # TB/s
PEAK_TFLOPS= 121.0       # dense bf16
UTIL       = 0.90        # --gpu-memory-utilization
RESERVE_GB = 1.5         # activations, CUDA graphs, NCCL
MBU        = 0.70        # realistic achieved fraction of peak bandwidth

kv_tok  = 2 * LAYERS * KV_HEADS * HEAD_DIM * KV_BYTES
weights = P * W_BYTES
budget  = UTIL * HBM_GB * 1e9 - weights - RESERVE_GB * 1e9

print(f"KV per token      : {kv_tok/1024:.1f} KiB")
print(f"Weights           : {weights/1e9:.2f} GB")
print(f"KV budget         : {budget/1e9:.2f} GB")
print(f"Ridge point       : {PEAK_TFLOPS*1e12/(BW_TBS*1e12):.0f} FLOP/byte")

for S in (512, 2048, 8192):
    print(f"\n--- context {S} ---")
    print(f"  B_max (KV ceiling): {budget/(kv_tok*S):.0f}")
    for B in (1, 8, 32, 64, 128):
        byts = weights + B * S * kv_tok
        if byts > budget + weights:
            print(f"  B={B:4d}  does not fit"); continue
        t_mem = byts / (BW_TBS * 1e12 * MBU)
        print(f"  B={B:4d}  ITL floor {t_mem*1e3:6.2f} ms   "
              f"throughput {B/t_mem:8.0f} tok/s   "
              f"intensity {B:4d} vs ridge {PEAK_TFLOPS*1e12/(BW_TBS*1e12):.0f}")
```

| Predicted, before measuring | Value |
| :--- | ---: |
| KV per token | `___` KiB |
| Weight bytes | `___` GB |
| KV budget | `___` GB |
| Ridge point | `___` FLOP/byte |
| $B_{\max}$ at 2K context | `___` |
| ITL floor at $B = 32$, 2K | `___` ms |

---

## Part 1: Lab 1 — The Batch-Size Sweep

**Claim under test** ([Note 2 §2.1](02_batching.md)): throughput rises far faster than ITL as batch
grows, because the weight read is amortized while KV traffic is not.

```bash
MODEL=meta-llama/Llama-3.2-1B-Instruct
mkdir -p results

for C in 1 2 4 8 16 32 64 128 256; do
  vllm bench serve \
    --model $MODEL --base-url http://localhost:8000 \
    --dataset-name random --random-input-len 2048 --random-output-len 128 \
    --max-concurrency $C --num-prompts $((C * 10)) \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --result-filename results/sweep_c${C}.json
  sleep 5
done
```

While it runs, in a second terminal, capture what the *server* thought was happening — this is the
part most people skip and it is what makes the results interpretable:

```bash
while true; do
  curl -s localhost:8000/metrics \
    | grep -E 'num_requests_(running|waiting)|gpu_cache_usage_perc|num_preemptions_total' \
    | grep -v '^#' | tr '\n' ' '
  echo " @ $(date +%s)"
  sleep 2
done | tee results/server_state.log
```

### Results

| Concurrency | Achieved running batch | TTFT p50 (ms) | ITL p50 (ms) | **ITL predicted** | Output tok/s | KV usage % | Preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 2 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 4 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 8 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 16 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 32 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 64 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 128 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 256 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |

### What to Check

- [ ] **Throughput rises much faster than ITL.** Notes predict ~47× throughput for ~5× ITL across
      this range. Compute your own ratio: `___`×  throughput vs `___`× ITL.
- [ ] **The throughput curve is concave** and flattens as KV traffic overtakes weight traffic.
      Your predicted crossover is at $B \cdot S = Pw/\text{KV}_{\text{tok}}$ = `___`.
- [ ] **Observed ITL ÷ predicted floor** stays in a narrow band. Record it: `___`. If it is
      1.3–1.6 you are memory-bound and the model works. If it drifts upward with batch, something
      else is entering the step.
- [ ] **TTFT stays flat, then climbs sharply.** The knee is where the server saturates.

!!! tip "The most likely surprise"
      At concurrency 1–4 the observed ITL is often **much worse** than the floor predicts, because
      kernel launch overhead and Python-side per-step cost are fixed and no longer amortized. That
      is real and worth seeing; it is the mechanism behind [Note 4](04_diagnostic_playbook.md)'s
      "MBU below 50% at small batch" branch. Re-run concurrency 1 with `--enforce-eager` on the
      server to see the effect get dramatically worse, which isolates CUDA graphs as the cause.

---

## Part 2: Lab 2 — Find the KV Ceiling

**Claim under test** ([Note 3 §2.2](03_kv_cache.md)): concurrency is capped by
$\text{budget} / (\text{KV}_{\text{tok}} \times S)$, and exceeding it produces preemption, not
graceful degradation.

```bash
# Long context, high concurrency — deliberately past the ceiling.
for C in 16 32 64 128 256; do
  vllm bench serve --model $MODEL --base-url http://localhost:8000 \
    --dataset-name random --random-input-len 8192 --random-output-len 64 \
    --max-concurrency $C --num-prompts $((C * 4)) \
    --percentile-metrics ttft,tpot --metric-percentiles 50,99 \
    --save-result --result-filename results/kv_c${C}.json
  curl -s localhost:8000/metrics | grep -E 'num_preemptions_total' | grep -v '^#'
done
```

### Results

| Concurrency | KV usage % | Preemptions (cumulative) | TTFT p50 | TTFT p99 | Output tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | `___` | `___` | `___` | `___` | `___` |
| 32 | `___` | `___` | `___` | `___` | `___` |
| 64 | `___` | `___` | `___` | `___` | `___` |
| 128 | `___` | `___` | `___` | `___` | `___` |
| 256 | `___` | `___` | `___` | `___` | `___` |

| Comparison | Value |
| :--- | ---: |
| $B_{\max}$ computed in Part 0 | `___` |
| Concurrency at which preemptions first appear | `___` |
| Engine-reported KV cache size (tokens) ÷ 8192 | `___` |
| **Agreement within ±20%?** | `___` |

### What to Check

- [ ] Preemptions are **zero** below the ceiling and rise sharply above it. This is the single
      cleanest signal in the whole lab.
- [ ] **TTFT p99 shows a cliff**, not a ramp, at the ceiling — the signature from
      [Note 4](04_diagnostic_playbook.md)'s four-signature table.
- [ ] **Throughput falls** past the ceiling rather than plateauing, because recomputation burns
      prefill FLOPs on work already done.
- [ ] Your computed $B_{\max}$ is within ~20% of the observed knee. If it is far off, the usual
      culprit is the reserve term $R$ — read the engine's startup log for its actual KV allocation.

---

## Part 3: Lab 3 — Chunked Prefill and Head-of-Line Blocking

**Claim under test** ([Note 2 §3.1](02_batching.md)): a long prefill landing in a decode batch
inflates ITL p99 dramatically, and chunking converts one large spike into several small ones.

```bash
# Server A: large token budget → long prefills go through in one step.
vllm serve $MODEL --port 8000 --max-num-batched-tokens 16384 --max-model-len 16384

# Server B: small token budget → prefills are chunked.
vllm serve $MODEL --port 8001 --max-num-batched-tokens 512  --max-model-len 16384
```

Drive each with a **mixed** workload — steady short decodes plus occasional long prompts, which is
what makes the effect appear:

```bash
for PORT in 8000 8001; do
  # background: steady short-prompt decode load
  vllm bench serve --model $MODEL --base-url http://localhost:$PORT \
    --dataset-name random --random-input-len 128 --random-output-len 512 \
    --max-concurrency 16 --num-prompts 160 \
    --percentile-metrics itl,tpot --metric-percentiles 50,95,99 \
    --save-result --result-filename results/hol_short_${PORT}.json &
  sleep 3
  # foreground: occasional long prefills injected into the same server
  vllm bench serve --model $MODEL --base-url http://localhost:$PORT \
    --dataset-name random --random-input-len 8192 --random-output-len 16 \
    --max-concurrency 1 --num-prompts 8 --request-rate 0.5 \
    --save-result --result-filename results/hol_long_${PORT}.json
  wait
done
```

### Results

| | Server A (16384 budget) | Server B (512 budget) |
| :--- | ---: | ---: |
| Short-request ITL p50 | `___` ms | `___` ms |
| Short-request **ITL p99** | `___` ms | `___` ms |
| **p99 / p50 ratio** | `___` | `___` |
| Long-request TTFT p50 | `___` ms | `___` ms |
| Overall output tok/s | `___` | `___` |

### What to Check

- [ ] Server A's **ITL p99 is many times its p50**; Server B's ratio is much closer to 1. This is
      head-of-line blocking, seen directly.
- [ ] Server B's **long-request TTFT is slightly worse.** That is the cost of chunking, and seeing
      it is what stops you from describing chunked prefill as a free win.
- [ ] Total throughput is roughly unchanged — chunking moves latency around, it does not create it.
- [ ] Try `--max-num-batched-tokens 128` on a third server. Prefill should get *slower* overall as
      the chunk falls below the ridge point ([Note 2 §3.2](02_batching.md)). Record: `___`.

---

## Part 4: Lab 4 — Prefix Caching

**Claim under test** ([Note 3 §4.2](03_kv_cache.md)): prefix caching reduces TTFT in proportion to
the shared fraction of the prompt, and does nothing for ITL.

```bash
vllm serve $MODEL --port 8000 --enable-prefix-caching   # (default in V1)
vllm serve $MODEL --port 8001 --no-enable-prefix-caching
```

Use the `sonnet` dataset with a long fixed prefix, or generate your own shared-prefix workload:

```bash
python - <<'PY'
import json, random
prefix = "You are a helpful assistant. " * 200      # ~1000 shared tokens
out = [{"prompt": prefix + f"Question {i}: explain topic {random.randint(0,999)}.",
        "completion": ""} for i in range(200)]
json.dump(out, open("shared_prefix.json", "w"))
PY
```

### Results

| | Prefix caching ON | Prefix caching OFF |
| :--- | ---: | ---: |
| TTFT p50, first pass (cold) | `___` ms | `___` ms |
| TTFT p50, second pass (warm) | `___` ms | `___` ms |
| ITL p50 | `___` ms | `___` ms |
| `prefix_cache_hits / queries` | `___` | 0 |

### What to Check

- [ ] **Warm-pass TTFT falls by roughly the shared fraction.** With a 1,000-token shared prefix in a
      1,050-token prompt, expect ~90%+ reduction. Yours: `___`%.
- [ ] **ITL is unchanged.** Prefix caching is a prefill optimization only — confirming this is more
      valuable than confirming the TTFT win, because it is the part people get wrong.
- [ ] Move the shared text to the **end** of the prompt and re-run. The hit rate should collapse to
      ~0, because matching starts at position 0. This is the single most instructive five minutes in
      the lab.

---

## Part 5: Optional Labs

### Lab 5 — Quantization ([Note 5](05_quantization.md))

```bash
vllm serve $MODEL --port 8000                                   # bf16 baseline
vllm serve $MODEL --port 8001 --quantization fp8                # FP8 W8A8 (Hopper+)
vllm serve $MODEL --port 8002 --quantization fp8 --kv-cache-dtype fp8
```

| Configuration | ITL @ B=1 | ITL @ B=32 | ITL @ B=128 | $B_{\max}$ @ 8K | tok/s @ B=128 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| bf16 | `___` | `___` | `___` | `___` | `___` |
| FP8 weights | `___` | `___` | `___` | `___` | `___` |
| FP8 weights + FP8 KV | `___` | `___` | `___` | `___` | `___` |

- [ ] **The FP8-weights speedup shrinks as batch grows** — the KV term is untouched. Predicted from
      [Note 5 §2.1](05_quantization.md); observed: `___`.
- [ ] **Adding FP8 KV restores the win at large batch** *and* roughly doubles $B_{\max}$.
- [ ] Run a quick quality check — perplexity plus a few dozen prompts compared against bf16 output —
      to see for yourself how insensitive perplexity is.

### Lab 6 — Speculative Decoding ([Note 8](08_speculative_decoding.md))

```bash
vllm serve $MODEL --port 8001 \
  --speculative-config '{"method":"ngram","num_speculative_tokens":4,
                         "prompt_lookup_max":8,"prompt_lookup_min":3}'
```

Test on two workloads deliberately: a **summarization** prompt (output copies the input heavily) and
an **open-ended creative** prompt.

| Workload | Acceptance rate | ITL @ B=1 | ITL @ B=32 | ITL @ B=128 |
| :--- | ---: | ---: | ---: | ---: |
| Summarization, spec off | — | `___` | `___` | `___` |
| Summarization, spec on | `___` | `___` | `___` | `___` |
| Creative, spec on | `___` | `___` | `___` | `___` |

- [ ] Acceptance rate differs **enormously** between the two workloads — this is the point of the lab
      and the reason $\alpha$ must be measured in production, not in a benchmark.
- [ ] Speedup shrinks as batch grows, and the erosion is faster than the pure model predicts because
      the draft's own cost grows too.
- [ ] Check whether $(1 - \alpha^{k+1})/(1-\alpha)$ predicts your observed tokens-per-verify: `___`.

---

## Part 6: Plotting and Writing Up

```python
# plot.py — the three figures worth having.
import json, glob, matplotlib.pyplot as plt

rows = []
for f in sorted(glob.glob("results/sweep_c*.json")):
    d = json.load(open(f))
    rows.append((d["max_concurrency"], d["median_itl_ms"],
                 d["output_throughput"], d["median_ttft_ms"]))
rows.sort()
c, itl, tput, ttft = zip(*rows)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(c, itl, "o-");  ax[0].set(xscale="log", xlabel="concurrency", ylabel="ITL p50 (ms)",
                                     title="ITL vs batch — should rise gently")
ax[1].plot(c, tput, "o-"); ax[1].set(xscale="log", xlabel="concurrency", ylabel="output tok/s",
                                     title="Throughput vs batch — concave, saturating")
ax[2].plot(c, ttft, "o-"); ax[2].set(xscale="log", xlabel="concurrency", ylabel="TTFT p50 (ms)",
                                     title="TTFT vs batch — flat, then a knee")
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/curves.png", dpi=150)
```

Overlay the **predicted** ITL floor from `predict.py` on the first panel. The gap between the two
lines *is* your MBU, and a plot of that gap across batch sizes is more informative than any single
number.

### When Measurement Disagrees With Prediction

This is where the real learning happens. Work down the list:

| Symptom | Most likely cause | Check |
| :--- | :--- | :--- |
| ITL much worse than floor at **small** batch | Kernel launch / per-step overhead not amortized | Compare with `--enforce-eager`; the gap should widen |
| ITL much worse than floor at **all** batches | Wrong bandwidth assumption, or a bad attention backend | `nvidia-smi -q -d CLOCK` for throttling; check the selected backend in the startup log |
| ITL *better* than floor | Your context is shorter than assumed — actual KV in flight is lower | Use `request_prompt_tokens` mean, not the configured length |
| $B_{\max}$ far below prediction | Reserve term $R$ larger than assumed | Read the engine's reported KV cache size at startup |
| Throughput flat across concurrency | Load generator is the bottleneck | `num_requests_waiting` ≈ 0 → [Note 2 §5.1](02_batching.md) |
| Everything noisy ±20% | Thermal throttling, shared tenancy, or too few prompts | Raise `--num-prompts`; check clocks; repeat runs |

**Write the disagreements into the notes.** A note that says "the model predicts 7.4 ms and I
measured 11.2 ms, and here is why" is worth more in an interview than one that only contains the
prediction.

---

## Common Follow-Up Questions

**1. Why sweep concurrency rather than `max_num_seqs`?**
Because `max_num_seqs` is a ceiling, not a target — the achieved batch is whatever the offered load
produces, capped by that ceiling and by the KV budget. Sweeping the cap while holding load fixed
often produces three identical measurements, which is exactly the failure mode described in
[Note 2 §5.1](02_batching.md). Sweep the load, and log the achieved batch so you know which point
on the surface you actually sampled.

**2. Why record `num_requests_running` alongside the client-side numbers?**
Because it is the only way to know which point on the throughput/latency surface a run corresponds
to. Client-side concurrency is offered load; the server's running batch is what actually determines
step time. Without it, a flat result is uninterpretable — you cannot distinguish "the knob does
nothing" from "the knob was never engaged."

**3. My measured ITL is 1.5× the predicted floor. Is the model wrong?**
No — that is the expected MBU of 65–70%. The floor assumes 100% of peak bandwidth, which no real
kernel achieves. A ratio of 1.3–1.6 confirms you are memory-bound and the model is working. Worry
when the ratio is above 2, or when it *changes* with batch size, since both indicate something other
than weight and KV reads is consuming the step.

**4. What single experiment best demonstrates that decode is memory-bound?**
Lab 1's throughput column. Going from batch 1 to batch 128 multiplies throughput by roughly 40–50×
while multiplying ITL by only about 5×. If decode were compute-bound, throughput would be flat —
each token would cost the same arithmetic regardless of how many sequences share the step. The
asymmetry is only possible because the dominant cost is a weight read that is shared across the
batch.

**5. Why does prefix caching stop working when I move the shared text to the end?**
Because matching is a hash chain from position 0: a block's identity depends on every token before
it, so a shared *suffix* preceded by different content hashes differently and cannot be reused. This
is the single most actionable thing in the lab — putting the system prompt and few-shot examples
first, and per-user content last, is free TTFT that many deployments give away.

**6. How much should this lab cost?**
Under \$10 on option A. Labs 1–4 are about two hours of GPU time including setup, and the optional
labs add another hour. Keeping it cheap is deliberate: the goal is to see four or five curve shapes
with your own eyes, not to produce a publishable benchmark, and the marginal value of a fifth
significant figure is zero compared with understanding why the third one is where it is.
