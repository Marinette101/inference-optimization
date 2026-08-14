# 附录 C：一手资料阅读清单

带注解，按「对准备推理性能岗位的人有多大用」排序——不按时间也不按字母。本套笔记里每一个论断，要么追溯到这里的某一项，要么追溯到你自己能重做一遍的算术。

!!! info "溯源信息"
    链接截至 2026-08 有效。源码路径指 vLLM **V1** 引擎 v0.9–v0.10 的布局；发布版本会挪动文件，所以同时给出**符号名**，那才是稳定的部分。路径漂移时请 `grep -r "<符号名>"`。

---

## 第一部分：先读这四份

单位篇幅理解收益最高的四份。

| 资料 | 为什么 | 笔记 |
| :--- | :--- | :--- |
| **[Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**（vLLM，SOSP '23） | 那次碎片测量（浪费 60–80%）和 block table 设计。关于「卡住服务的是容量而不是算力」最清楚的陈述 | [3](03_kv_cache.md) |
| **[FlashAttention](https://arxiv.org/abs/2205.14135)** + **[FlashAttention-2](https://arxiv.org/abs/2307.08691)** | IO 复杂度这套框架。读 FA-1 的 §2–3 看分块与在线 softmax；读 FA-2 的 §3 看为什么非矩阵乘 FLOPs 很贵 | [6](06_attention_kernels.md) |
| **[Orca: Distributed Serving with Iteration-Level Scheduling](https://www.usenix.org/conference/osdi22/presentation/yu)**（OSDI '22） | 连续批处理。很短，整个想法在前六页 | [2](02_batching.md) |
| **[Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)**（Pope et al., 2022） | 对推理 roofline 最好的解析式处理，切分策略是被**推导**出来而不是被断言的。**这份清单上最被低估的一篇** | [1](01_prefill_vs_decode.md)、[7](07_parallelism.md) |

---

## 第二部分：按主题

### Roofline 与性能建模

| 资料 | 为什么 |
| :--- | :--- |
| [Roofline: An Insightful Visual Performance Model](https://dl.acm.org/doi/10.1145/1498765.1498785)（Williams et al., 2009） | 原始出处。一般情形下的算术强度与 ridge point |
| [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices)（Databricks） | 明确区分 MBU 与 MFU 的地方 |
| [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/)（Kipply） | 细致的 FLOP 与字节记账，包含大多数材料略过的项 |
| NVIDIA H100 / H200 / Blackwell 架构白皮书 | [附录 A](appendix_numbers.md) 里每个带宽和算力数字的来源。**读脚注**：稠密 vs 稀疏会让数字差 2 倍 |

### 注意力

| 资料 | 为什么 |
| :--- | :--- |
| [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)（Milakov & Gimelshein, 2018） | 那个递推本身，四页，早于 FlashAttention |
| [FlashAttention-3](https://arxiv.org/abs/2407.08608) | Hopper：warp specialization、TMA、softmax 与 GEMM 重叠 |
| [FlashDecoding](https://pytorch.org/blog/flash-decoding/) | Decode 阶段的变体；为什么小 batch 下需要切分 KV |
| [GQA: Training Generalized Multi-Query Transformer Checkpoints](https://arxiv.org/abs/2305.13245) | 为什么胜出的是 GQA 而不是 MQA，含 uptraining 成本 |
| [DeepSeek-V2](https://arxiv.org/abs/2405.04434) / [V3](https://arxiv.org/abs/2412.19437) | MLA。V2 的 §2.1 描述最清楚；V3 增加了 MTP 与 FP8 训练栈 |
| [Triton fused-attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) | 约 200 行可读代码。**真正理解这个算法最快的路径** |

### 量化

| 资料 | 为什么 |
| :--- | :--- |
| [SmoothQuant](https://arxiv.org/abs/2211.10438) | 激活离群值问题与迁移技巧，讲得干净 |
| [AWQ](https://arxiv.org/abs/2306.00978) | 激活感知的权重重要性——那个能推广的想法 |
| [GPTQ](https://arxiv.org/abs/2210.17323) | 二阶误差补偿；比 AWQ 更难读 |
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)（NVIDIA/Arm/Intel） | E4M3 与 E5M2，以及为什么指数位解决了离群值问题 |
| [llm-compressor](https://github.com/vllm-project/llm-compressor) | 在 vLLM 生态里量化 checkpoint 实际是怎么造出来的 |

### 批处理、调度、分离

| 资料 | 为什么 |
| :--- | :--- |
| [SARATHI](https://arxiv.org/abs/2308.16369) / [Sarathi-Serve](https://arxiv.org/abs/2403.02310)（OSDI '24） | Chunked prefill 的出处与「无停顿调度」论证 |
| [DistServe](https://arxiv.org/abs/2401.09670)（OSDI '24） | 以 goodput 为目标的 prefill/decode 分离。**读加速数字时注意它的基线** |
| [Splitwise](https://arxiv.org/abs/2311.18677) | 两阶段用异构硬件的分离方案 |
| [Mooncake](https://arxiv.org/abs/2407.00079) | 以 KV 存储为中心的生产级分离架构 |
| [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) | 把前缀共享当作一等数据结构而不是缓存 |

### 投机解码

| 资料 | 为什么 |
| :--- | :--- |
| [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)（Leviathan et al.） | 算法与无损性证明。**仔细读拒绝采样那一节** |
| [Accelerating LLM Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)（DeepMind） | 同期独立推导；另一种有用的讲法 |
| [Medusa](https://arxiv.org/abs/2401.10774) | 多 head 加树状注意力 |
| [EAGLE](https://arxiv.org/abs/2401.15077) / [EAGLE-2](https://arxiv.org/abs/2406.16858) / EAGLE-3 | 特征空间起草；目前「接受率/成本」最优 |

### 并行与多机

| 资料 | 为什么 |
| :--- | :--- |
| [Megatron-LM](https://arxiv.org/abs/1909.08053) | 「先列后行」的张量并行模式，至今仍是标准 |
| [GPipe](https://arxiv.org/abs/1811.06965) / [PipeDream](https://arxiv.org/abs/1806.03377) | 流水线调度与气泡公式 |
| [DeepSpeed-Inference](https://arxiv.org/abs/2207.00032) | 面向推理的并行权衡 |
| [LeaderWorkerSet](https://github.com/kubernetes-sigs/lws) + `keps/` | 编排一侧：gang 调度、rank 身份、以组为界的故障。也见我的 [lws-deep-dive](https://github.com/Marinette101/lws-deep-dive) 笔记 |

### 机密计算

| 资料 | 为什么 |
| :--- | :--- |
| [NVIDIA Confidential Computing on H100](https://docs.nvidia.com/confidential-computing-deployment-guide.pdf) | 设备侧模型：HBM 隔离、SPDM 会话、加密 PCIe。**引用任何开销数字之前先读这个** |
| [AMD SEV-SNP 白皮书](https://www.amd.com/system/files/TechDocs/SEV-SNP-strengthening-vm-isolation-with-integrity-protection-and-more.pdf) | 内存加密与 RMP 完整性机制 |
| [Intel TDX 架构规范](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-trust-domain-extensions.html) | CPU 侧的另一种实现 |
| 我的 [llm-cc-in-k8s](https://github.com/Marinette101/llm-cc-in-k8s) 笔记 | Kubernetes 部署一侧：attestation 流程、节点池、镜像处理 |

---

## 第三部分：值得一读的源码文件

按「每分钟的洞察量」排序。符号名是稳定的标识。

| 文件 | 符号 | 你能学到什么 |
| :--- | :--- | :--- |
| `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule` | **最有教益的一个文件。** Token 预算调度、running 优先于 waiting、抢占，以及 chunked prefill 如何白白掉出来 |
| `vllm/v1/core/kv_cache_manager.py` | `allocate_slots`、`get_computed_blocks` | 容量上限变成调度决策的地方。和调度器并排读 |
| `vllm/v1/core/block_pool.py` | `BlockPool`、`FreeKVCacheBlockQueue` | Block 分配、引用计数、LRU 驱逐 |
| `vllm/v1/core/kv_cache_utils.py` | `hash_block_tokens` | 为什么前缀匹配从位置 0 开始，以及 `extra_keys` 覆盖什么 |
| `vllm/model_executor/layers/linear.py` | `RowParallelLinear.forward` | [笔记 7](07_parallelism.md) 里算过成本的那次 all-reduce——它就是最后一行 |
| `vllm/v1/worker/gpu_worker.py` | `determine_available_memory` | KV 预算在启动时到底是怎么算出来的 |
| `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionImpl.forward` | Prefill/decode 的区分变成 kernel 分派的地方 |
| `vllm/config.py` | `SchedulerConfig`、`CacheConfig`、`ParallelConfig` | 本套笔记里每一个旋钮，附校验逻辑与真实默认值 |
| `vllm/v1/spec_decode/` | `NgramProposer`、`EagleProposer` | 起草，以及接受率统计 |
| `vllm/distributed/kv_transfer/` | `KVConnectorBase_V1` | 分离部署的接口 |
| `vllm/distributed/device_communicators/custom_all_reduce.py` | `CustomAllreduce` | 为什么小消息延迟值得为它写一个定制 kernel |

**如果只读一个：** `Scheduler.schedule`，开着[笔记 2](02_batching.md)。本套笔记里每一个 trade-off，都是那个函数里的一个分支。

---

## 第四部分：工具

| 工具 | 用途 |
| :--- | :--- |
| `vllm bench serve` / `benchmarks/benchmark_serving.py` | 受控负载下的 TTFT / ITL / TPOT 分位数 |
| `vllm bench latency` / `throughput` | 单一形状的微基准 |
| vLLM Prometheus 端点（`/metrics`） | [笔记 4](04_diagnostic_playbook.md) 用到的每个计数器 |
| DCGM（`dcgmi dmon -e 1002,1004,1005`） | `SM_ACTIVE`、`PIPE_TENSOR_ACTIVE`、`DRAM_ACTIVE`——真正的利用率信号 |
| Nsight Systems / Compute | MBU 低得无法解释时做 kernel 级归因 |
| `lm-evaluation-harness` | 量化的任务级质量评测 |
| [RULER](https://github.com/NVIDIA/RULER) | 长上下文评测——能抓到 KV 量化损伤的那一层 |

---

## 第五部分：配套笔记仓库

| 仓库 | 重叠之处 |
| :--- | :--- |
| [vllm-learning-notes](https://github.com/Marinette101/vllm-learning-notes) | vLLM 内部机制的深入；本套笔记在引擎侧的对应物 |
| [lws-deep-dive](https://github.com/Marinette101/lws-deep-dive) | 多机服务编排；[笔记 7](07_parallelism.md) 与[笔记 10](10_disaggregated_serving.md) 的直接延续 |
| [llm-cc-in-k8s](https://github.com/Marinette101/llm-cc-in-k8s) | 机密计算部署；[笔记 9](09_confidential_computing.md) 的平台侧 |
| [k8s-deep-dive](https://github.com/Marinette101/k8s-deep-dive) | 支撑以上一切的控制平面基础 |
