# Appendix C: Primary Source Reading List

Annotated, ordered by usefulness to someone preparing for an inference-performance role — not
chronologically or alphabetically. Every claim in these notes traces to something here or to
arithmetic you can redo yourself.

!!! info "Provenance"
    Links current as of 2026-08. Source paths refer to the vLLM **V1** engine at the v0.9–v0.10
    layout; releases move files, so the **symbol names** are given alongside and are the durable
    part. `grep -r "<symbol>"` if a path has drifted.

---

## Part 1: Read These First

The four that give the highest understanding per page.

| Source | Why | Note |
| :--- | :--- | :--- |
| **[Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)** (vLLM, SOSP '23) | The fragmentation measurement (60–80% wasted) and the block-table design. The clearest statement of why capacity, not compute, caps serving | [3](03_kv_cache.md) |
| **[FlashAttention](https://arxiv.org/abs/2205.14135)** + **[FlashAttention-2](https://arxiv.org/abs/2307.08691)** | The IO-complexity framing. Read §2–3 of FA-1 for tiling and online softmax; FA-2 §3 for why non-matmul FLOPs are expensive | [6](06_attention_kernels.md) |
| **[Orca: Distributed Serving with Iteration-Level Scheduling](https://www.usenix.org/conference/osdi22/presentation/yu)** (OSDI '22) | Continuous batching. Short and the whole idea is in the first six pages | [2](02_batching.md) |
| **[Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)** (Pope et al., 2022) | The best analytical treatment of the roofline for inference, with partitioning strategies derived rather than asserted. **The single most underrated paper on this list** | [1](01_prefill_vs_decode.md), [7](07_parallelism.md) |

---

## Part 2: By Topic

### Roofline and Performance Modeling

| Source | Why |
| :--- | :--- |
| [Roofline: An Insightful Visual Performance Model](https://dl.acm.org/doi/10.1145/1498765.1498785) (Williams et al., 2009) | The original. Arithmetic intensity and the ridge point, in the general case |
| [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) (Databricks) | Where the MBU-versus-MFU distinction is made explicitly |
| [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) (Kipply) | Careful FLOP and byte accounting, including the terms most treatments skip |
| NVIDIA H100 / H200 / Blackwell architecture whitepapers | The source for every bandwidth and FLOP number in [Appendix A](appendix_numbers.md). Read the footnotes: dense versus sparse changes the number by 2× |

### Attention

| Source | Why |
| :--- | :--- |
| [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (Milakov & Gimelshein, 2018) | The recurrence itself, four pages, predating FlashAttention |
| [FlashAttention-3](https://arxiv.org/abs/2407.08608) | Hopper: warp specialization, TMA, overlapping softmax with GEMM |
| [FlashDecoding](https://pytorch.org/blog/flash-decoding/) | The decode-phase variant; why KV-splitting is needed at small batch |
| [GQA: Training Generalized Multi-Query Transformer Checkpoints](https://arxiv.org/abs/2305.13245) | Why GQA rather than MQA won, with the uptraining cost |
| [DeepSeek-V2](https://arxiv.org/abs/2405.04434) / [V3](https://arxiv.org/abs/2412.19437) | MLA. §2.1 of V2 is the clearest description; V3 adds MTP and the FP8 training stack |
| [Triton fused-attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) | ~200 readable lines. **The fastest way to actually understand the algorithm** |

### Quantization

| Source | Why |
| :--- | :--- |
| [SmoothQuant](https://arxiv.org/abs/2211.10438) | The activation-outlier problem and the migration trick, stated cleanly |
| [AWQ](https://arxiv.org/abs/2306.00978) | Activation-aware weight importance — the idea that generalizes |
| [GPTQ](https://arxiv.org/abs/2210.17323) | Second-order error compensation; heavier reading than AWQ |
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) (NVIDIA/Arm/Intel) | E4M3 versus E5M2 and why an exponent field solves the outlier problem |
| [llm-compressor](https://github.com/vllm-project/llm-compressor) | How quantized checkpoints are actually produced in the vLLM ecosystem |

### Batching, Scheduling, Disaggregation

| Source | Why |
| :--- | :--- |
| [SARATHI](https://arxiv.org/abs/2308.16369) / [Sarathi-Serve](https://arxiv.org/abs/2403.02310) (OSDI '24) | Chunked prefill: origin and the stall-free scheduling argument |
| [DistServe](https://arxiv.org/abs/2401.09670) (OSDI '24) | Prefill/decode disaggregation with goodput as the objective. Note the baseline when reading the speedups |
| [Splitwise](https://arxiv.org/abs/2311.18677) | Disaggregation with heterogeneous hardware per phase |
| [Mooncake](https://arxiv.org/abs/2407.00079) | A production KV-store-centric disaggregated architecture |
| [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) | Prefix sharing as a first-class data structure rather than a cache |

### Speculative Decoding

| Source | Why |
| :--- | :--- |
| [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (Leviathan et al.) | The algorithm and the losslessness proof. Read the rejection-sampling section carefully |
| [Accelerating LLM Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) (DeepMind) | Concurrent independent derivation; a different and useful exposition |
| [Medusa](https://arxiv.org/abs/2401.10774) | Multiple heads plus tree attention |
| [EAGLE](https://arxiv.org/abs/2401.15077) / [EAGLE-2](https://arxiv.org/abs/2406.16858) / EAGLE-3 | Feature-space drafting; the current best acceptance-per-cost |

### Parallelism and Multi-Host

| Source | Why |
| :--- | :--- |
| [Megatron-LM](https://arxiv.org/abs/1909.08053) | The column-then-row tensor-parallel pattern, still the standard |
| [GPipe](https://arxiv.org/abs/1811.06965) / [PipeDream](https://arxiv.org/abs/1806.03377) | Pipeline scheduling and the bubble formula |
| [DeepSpeed-Inference](https://arxiv.org/abs/2207.00032) | Inference-specific parallelism trade-offs |
| [LeaderWorkerSet](https://github.com/kubernetes-sigs/lws) + `keps/` | The orchestration side: gang scheduling, rank identity, group-scoped failure. See also my [lws-deep-dive](https://github.com/Marinette101/lws-deep-dive) notes |

### Confidential Computing

| Source | Why |
| :--- | :--- |
| [NVIDIA Confidential Computing on H100](https://docs.nvidia.com/confidential-computing-deployment-guide.pdf) | The device-side model: HBM isolation, SPDM sessions, encrypted PCIe. **Read this before quoting any overhead number** |
| [AMD SEV-SNP whitepaper](https://www.amd.com/system/files/TechDocs/SEV-SNP-strengthening-vm-isolation-with-integrity-protection-and-more.pdf) | Memory encryption and the RMP integrity mechanism |
| [Intel TDX architecture specification](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-trust-domain-extensions.html) | The alternative CPU-side implementation |
| My [llm-cc-in-k8s](https://github.com/Marinette101/llm-cc-in-k8s) notes | The Kubernetes deployment side: attestation flow, node pools, image handling |

---

## Part 3: Source Files Worth Reading

Ordered by insight per minute. Symbol names are the durable identifiers.

| File | Symbol | What you learn |
| :--- | :--- | :--- |
| `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule` | **The single most instructive file.** Token-budget scheduling, running-before-waiting, preemption, and where chunked prefill falls out for free |
| `vllm/v1/core/kv_cache_manager.py` | `allocate_slots`, `get_computed_blocks` | Where a capacity limit becomes a scheduling decision. Read alongside the scheduler |
| `vllm/v1/core/block_pool.py` | `BlockPool`, `FreeKVCacheBlockQueue` | Block allocation, refcounting, LRU eviction |
| `vllm/v1/core/kv_cache_utils.py` | `hash_block_tokens` | Why prefix matching starts at position 0, and what `extra_keys` covers |
| `vllm/model_executor/layers/linear.py` | `RowParallelLinear.forward` | The all-reduce costed out in [Note 7](07_parallelism.md) — it is the last line |
| `vllm/v1/worker/gpu_worker.py` | `determine_available_memory` | How the KV budget is actually computed at startup |
| `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionImpl.forward` | Where the prefill/decode distinction becomes kernel dispatch |
| `vllm/config.py` | `SchedulerConfig`, `CacheConfig`, `ParallelConfig` | Every knob in these notes, with its validation logic and real defaults |
| `vllm/v1/spec_decode/` | `NgramProposer`, `EagleProposer` | Drafting, and the acceptance accounting |
| `vllm/distributed/kv_transfer/` | `KVConnectorBase_V1` | The disaggregation interface |
| `vllm/distributed/device_communicators/custom_all_reduce.py` | `CustomAllreduce` | Why small-message latency justifies a custom kernel |

**If you read only one:** `Scheduler.schedule`, with [Note 2](02_batching.md) open. Every trade-off
in these notes is a branch in that function.

---

## Part 4: Tools

| Tool | Use |
| :--- | :--- |
| `vllm bench serve` / `benchmarks/benchmark_serving.py` | TTFT / ITL / TPOT percentiles under controlled load |
| `vllm bench latency` / `throughput` | Single-shape microbenchmarks |
| vLLM Prometheus endpoint (`/metrics`) | Every counter used in [Note 4](04_diagnostic_playbook.md) |
| DCGM (`dcgmi dmon -e 1002,1004,1005`) | `SM_ACTIVE`, `PIPE_TENSOR_ACTIVE`, `DRAM_ACTIVE` — the real utilization signals |
| Nsight Systems / Compute | Kernel-level attribution when MBU is unexplainably low |
| `lm-evaluation-harness` | Task-level quality evaluation for quantization |
| [RULER](https://github.com/NVIDIA/RULER) | Long-context evaluation — the tier that catches KV-quantization damage |

---

## Part 5: Companion Note Repositories

| Repo | Overlap |
| :--- | :--- |
| [vllm-learning-notes](https://github.com/Marinette101/vllm-learning-notes) | vLLM internals in depth; the engine-side counterpart to these notes |
| [lws-deep-dive](https://github.com/Marinette101/lws-deep-dive) | Multi-host serving orchestration; the direct continuation of [Note 7](07_parallelism.md) and [Note 10](10_disaggregated_serving.md) |
| [llm-cc-in-k8s](https://github.com/Marinette101/llm-cc-in-k8s) | Confidential computing deployment; the platform side of [Note 9](09_confidential_computing.md) |
| [k8s-deep-dive](https://github.com/Marinette101/k8s-deep-dive) | Control-plane fundamentals underneath all of the above |
