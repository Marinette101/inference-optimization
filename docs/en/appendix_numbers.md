# Appendix A: Numbers You Should Know Cold

One page. Everything here is either memorizable or derivable in ten seconds, and everything else in
these notes is built from it.

!!! info "Provenance"
    Hardware figures are vendor spec-sheet **dense** (non-sparse) peaks. Real kernels reach 60–80% of
    peak bandwidth and 40–70% of peak FLOP/s. Prices are illustrative mid-range rates and move
    quarter to quarter.

---

## 1. The Formula Card

| Quantity | Formula | Notes |
| :--- | :--- | :--- |
| **Arithmetic intensity** | $I = 2N/w$ | $N$ = tokens per forward pass, $w$ = bytes/weight. **In bf16, $I \approx N$** |
| **Ridge point** | $\pi / \beta$ | Peak FLOP/s ÷ peak bytes/s |
| **KV per token** | $2 \, n_L \, n_{\text{kv}} \, d_h \, b$ | Note the $n_{\text{kv}}$, not $n_{\text{heads}}$ |
| **KV budget** | $u M_{\text{HBM}} - Pw - R$ | $u$ = 0.9 default, $R$ = 1–3 GB/GPU |
| **Max concurrency** | $B_{\max} = \text{budget} / (\text{KV}_{\text{tok}} S)$ | Then check `max_num_seqs` and the ITL SLO |
| **Decode step floor** | $(Pw + B S \,\text{KV}_{\text{tok}}) / \beta$ | Divide by MBU ≈ 0.7 for realism |
| **MBU** | bytes per step ÷ (step time × $\beta$) | The decode metric. Expect 60–80% |
| **KV/weight crossover** | $B S = Pw / \text{KV}_{\text{tok}}$ | Where batching stops being free |
| **Prefill attention crossover** | $S \approx P / (n_L d)$ | Where TTFT turns quadratic |
| **Prefill FLOPs** | $2PS + 2 n_L S^2 d$ | Weights + causal attention |
| **Spec-decode tokens/verify** | $(1 - \alpha^{k+1})/(1-\alpha)$ | Ceiling $1/(1-\alpha)$ |
| **Pipeline bubble** | $(P-1)/(M+P-1)$ | $P$ stages, $M$ microbatches |
| **MoE experts touched** | $E\left[1 - (1 - k/E)^B\right]$ | Batch 1 → $k$; batch 64 → most |
| **Cost per 1M tokens** | $p N_{\text{GPU}} 10^6 / (3600 \cdot \text{tok/s} \cdot U)$ | $U$ is the dominant term |
| **KV-transfer hideability** | $R = \text{KV}_{\text{tok}} \pi_{\text{eff}} / (2P\beta_{\text{net}})$ | $< 1$ → hides behind prefill; independent of $S$ |

---

## 2. Hardware

| Accelerator | bf16 TFLOP/s | HBM GB | TB/s | **Ridge** | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| A100 80GB SXM | 312 | 80 | 2.04 | **153** | FP8: none |
| L40S | 362 | 48 | 0.864 | **419** | Poor decode economics |
| **H100 SXM** | **989** | **80** | **3.35** | **295** | FP8: 1,979 → ridge 591 |
| H200 SXM | 989 | 141 | 4.8 | **206** | Best \$/(TB/s) of the Hopper line |
| B200 (approx) | ~2,250 | 192 | 8.0 | ~281 | Vendor figures inconsistent; adds FP4 |
| TPU v5e | 197 | 16 | 0.819 | **241** | |
| TPU v5p | 459 | 95 | 2.765 | **166** | |
| TPU v6e | 918 | 32 | 1.64 | **560** | Compute-rich, bandwidth-poor |

| Interconnect | Bandwidth | Small-message latency |
| :--- | ---: | ---: |
| NVLink 4 (H100, per GPU) | ~450 GB/s | ~5–10 µs |
| PCIe Gen5 x16 | ~55 GB/s effective | ~1–2 µs |
| 400 Gbps IB / RoCE | ~50 GB/s | ~25–50 µs |
| 100 GbE | ~12 GB/s | ~50–100 µs |

**The number to remember: H100 ridge point ≈ 295 FLOP/byte.** Everything else can be re-derived
from it.

---

## 3. Models

| | Llama 3 8B | Llama 3 70B | DeepSeek-V3 |
| :--- | ---: | ---: | ---: |
| Parameters | 8.03 B | 70.6 B | 671 B (37 B active) |
| Layers | 32 | 80 | 61 |
| Hidden $d$ | 4,096 | 8,192 | 7,168 |
| Q heads / KV heads | 32 / 8 | 64 / 8 | MLA |
| Head dim | 128 | 128 | 128 (latent 512+64) |
| **bf16 weights** | **16.1 GB** | **141.2 GB** | ~1.3 TB |
| **KV/token bf16** | **128 KiB** | **320 KiB** | **~69 KiB** |
| Attention→quadratic at | ~61K tokens | ~107K tokens | — |
| KV/weight crossover ($BS$) | 122,500 | 430,000 | — |

### KV Cache Per Sequence

| Context | 8B | 70B | MLA (V3) |
| ---: | ---: | ---: | ---: |
| 2,048 | 256 MiB | 640 MiB | 137 MiB |
| 8,192 | **1.0 GiB** | **2.5 GiB** | 550 MiB |
| 32,768 | 4.0 GiB | 10 GiB | 2.2 GiB |
| 131,072 | 16 GiB | **40 GiB** | 8.6 GiB |

---

## 4. Reference Points on One H100

**Llama 3 8B, bf16, 80 GB H100, KV budget ≈ 54 GB**

| Quantity | 512 ctx | 2K ctx | 8K ctx | 32K ctx | 128K ctx |
| :--- | ---: | ---: | ---: | ---: | ---: |
| $B_{\max}$ | 811 | **202** | **50** | 12 | **3** |
| ITL floor @ B=32 (70% MBU) | 7.8 ms | **10.5 ms** | 21.5 ms | — | — |
| Throughput @ ceiling | ~18,100* | **~6,720** | ~1,663 | ~399 | ~100 |
| Cost / 1M out tok @ \$3/hr, U=1 | \$0.046* | **\$0.124** | \$0.501 | \$2.09 | \$8.33 |

\* At 512 context the default `max_num_seqs = 256` binds before the KV ceiling of 811, so the
throughput and cost figures are quoted at batch 256.

**Decode FLOP utilization on H100** = $\min(1, B/295)$: batch 1 → 0.3%, batch 32 → **11%**,
batch 128 → 43%, batch 256 → 87%.

---

## 5. Rules of Thumb

| Rule | Value |
| :--- | :--- |
| Realistic MBU (decode) | **60–80%** |
| Realistic MFU (prefill) | 40–70% |
| Below-which-something-is-wrong MBU | < 50% |
| vLLM block size | 16 tokens |
| Default `gpu_memory_utilization` | 0.90 |
| Minimum sane prefill chunk | **~512 tokens** |
| Reserve $R$ per GPU | 1–3 GB |
| Chat request: fraction of wall clock in decode | ~99% |
| GQA-8 vs MHA KV saving | **8×** |
| MLA vs MHA KV saving | ~57× |
| FP8 KV concurrency gain | **2×** |
| TP all-reduces per decode step | $2 \times n_{\text{layers}}$ |
| TP collective cost, 70B on 8×H100 | 0.8–1.6 ms/step (latency-bound) |
| Output tokens cost vs input tokens | ~5× |
| Cost multiplier from $U = 0.3$ | 3.3× |

---

## 6. Unit Conversions Worth Having Automatic

| | |
| :--- | :--- |
| 1 GB ÷ 3.35 TB/s | **0.30 ms** (H100 weight-read rate of thumb) |
| 16 GB (8B bf16) ÷ 3.35 TB/s | **4.8 ms** |
| 1 TFLOP ÷ 989 TFLOP/s | 1.0 µs |
| 1 B params, bf16 | 2 GB |
| 1 B params, one decode token | 2 GFLOP |
| 128 KiB/token × 8,192 tokens | 1 GiB |
| \$\ln(65504) \$ (fp16 overflow) | **11.09** — why softmax subtracts the max |
