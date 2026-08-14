# 笔记 3：KV Cache——真正的容量约束

问一句「这张 GPU 能同时服务多少个请求？」，答案几乎从来不在权重上。权重是固定的、一次性的成本。**KV cache 才是可变成本，它按「每序列每 token」计费，而且它才是真正会用完的东西。** 在一张 80 GB 的 H100 上跑 8B 模型，权重占 20% 显存，KV cache 基本占掉剩下的全部——所以每一个容量问题、每一个并发天花板、以及长上下文故事的大部分，都是 KV 的算术。

本篇推导**容量公式**，套到**真实模型**上，把**最大并发**写成一套显式流程，解释**碎片与 PagedAttention**，覆盖 **prefix caching**，给 **MQA / GQA / MLA / 滑动窗口**配上数字，最后量化**我自己那套基准网格里上下文窗口这一轴**到底做了什么。

!!! info "溯源信息"
    模型维度取自公开的 `config.json`。Block manager 的描述依据 vLLM **V1**（`vllm/v1/core/`）v0.9–v0.10 布局。显存预算算术假设 vLLM 默认的 `gpu_memory_utilization = 0.90`。

---

## 第一部分：推导容量公式

### 1.1 这些字节从哪来

在 decode 期间，第 $\ell$ 层的注意力需要**此前每一个位置**的 K 和 V 向量。重算它们等于每个 token 做一次完整 prefill，所以要缓存下来。对于一层里的一个 token，缓存持有：

- 一个 $n_{\text{kv heads}} \times d_{\text{head}}$ 元素的 K 向量，
- 一个同样大小的 V 向量。

再乘以层数、token 数、序列数和每元素字节数：

$$
\boxed{\;\text{KV bytes} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv heads}} \cdot d_{\text{head}} \cdot b \cdot S \cdot B\;}
$$

前面的 2 是 K 和 V；$b$ 是每元素字节数（bf16/fp16 为 2，fp8 为 1）。除 $S$ 和 $B$ 之外的一切都是架构属性，因此把它们收成一个「每 token 常数」很方便：

$$
\text{KV}_{\text{tok}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv heads}} \cdot d_{\text{head}} \cdot b
$$

**这就是每个模型要背下来的那个数。** 下游的一切——并发数、ITL、长上下文下的单 token 成本——都是 $\text{KV}_{\text{tok}}$ 乘上某个东西。

!!! note "公式里刻意没有的两样东西"
    它用的是 $n_{\text{kv heads}}$ 而不是 $n_{\text{heads}}$——这个区别**就是** GQA，弄错会把 Llama 3 70B 的 KV 算大 8 倍。另外它并不直接依赖隐藏维度 $d$，只通过 $n_{\text{kv heads}} \times d_{\text{head}}$ 起作用，而对 GQA 模型来说这个乘积远小于 $d$：Llama 3 70B 的 $d = 8192$，但 $n_{\text{kv}} \cdot d_{\text{head}} = 1024$。

### 1.2 套到真实模型上

| 模型 | 层数 | KV heads | $d_{\text{head}}$ | **$\text{KV}_{\text{tok}}$（bf16）** | 相对等价 MHA |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Llama 2 7B (MHA) | 32 | 32 | 128 | **512 KiB** | 1×（基线） |
| Llama 3 8B (GQA-4) | 32 | 8 | 128 | **128 KiB** | 小 4 倍 |
| Llama 3 70B (GQA-8) | 80 | 8 | 128 | **320 KiB** | 小 8 倍 |
| 假想的 MHA 版 70B | 80 | 64 | 128 | 2,560 KiB | — |
| Mistral 7B (GQA-4，SWA 4096) | 32 | 8 | 128 | 128 KiB，**封顶在 4,096 token** | 4× 且封顶 |
| DeepSeek-V3 (MLA) | 61 | — | 512 + 64 latent | **约 69 KiB** | 比其 MHA 等价形状小约 57 倍 |

DeepSeek 那一行会重塑你对这个主题的认识。一个 **671B 参数**的模型，其每 token KV cache **比 8B 的 Llama 还小**。在这里架构大幅胜过规模——这就是为什么 MLA 是近年来最具后果的、面向推理的架构变更（[§5.3](#53-mla)）。

### 1.3 换成能有体感的单位：每条序列

单条序列的 $\text{KV}_{\text{tok}} \times S$：

| 上下文 $S$ | Llama 3 8B | Llama 3 70B | DeepSeek-V3 (MLA) |
| ---: | ---: | ---: | ---: |
| 1,024 | 128 MiB | 320 MiB | 69 MiB |
| 4,096 | 512 MiB | 1.25 GiB | 275 MiB |
| 8,192 | **1.0 GiB** | **2.5 GiB** | 550 MiB |
| 32,768 | 4.0 GiB | 10 GiB | 2.2 GiB |
| 131,072 | 16 GiB | 40 GiB | 8.6 GiB |

**一条 128K 上下文的 Llama 3 70B 请求需要 40 GiB 的 KV cache**——一张 H100 整整一半的显存，只为一个用户。这个数字比本套笔记里任何其他数字都更能解释「长上下文为什么卖这个价」。

---

## 第二部分：计算最大并发

### 2.1 显存预算

vLLM 的启动期记账方式，对每种引擎都有代表性：

$$
\text{KV 预算} = \underbrace{u \cdot M_{\text{HBM}}}_{\text{允许使用}} - \underbrace{P \cdot w}_{\text{权重}} - \underbrace{R}_{\substack{\text{激活、CUDA graph、}\\ \text{NCCL buffer、碎片}}}
$$

其中 $u$ 是 `--gpu-memory-utilization`（默认 0.90），$R$ 每卡通常 1–3 GB，开启 CUDA graph 和 `max_num_batched_tokens` 较大时更多。

**算例：单卡 80 GB H100 上的 Llama 3 8B**

| 项 | 数值 |
| :--- | ---: |
| HBM | 80.0 GB |
| × 0.90 utilization | 72.0 GB |
| − 权重（bf16） | − 16.1 GB |
| − 激活 / graph / NCCL | − 约 1.5 GB |
| **= KV 预算** | **≈ 54.4 GB** |

**算例：8 × H100（TP=8）上的 Llama 3 70B**

| 项 | 数值 |
| :--- | ---: |
| 聚合 HBM | 640 GB |
| × 0.90 | 576 GB |
| − 权重 | − 141.2 GB |
| − 激活 / graph / NCCL（×8） | − 约 12 GB |
| **= KV 预算** | **≈ 423 GB** |

### 2.2 最大并发

$$
B_{\max} = \left\lfloor \frac{\text{KV 预算}}{\text{KV}_{\text{tok}} \times S} \right\rfloor
$$

| 上下文 $S$ | **单卡 H100 上的 8B**（54.4 GB） | **8×H100 上的 70B**（423 GB） |
| ---: | ---: | ---: |
| 1,024 | 405 | 1,260 |
| 2,048 | 202 | 630 |
| 4,096 | 101 | 315 |
| 8,192 | **50** | **157** |
| 32,768 | 12 | 39 |
| 131,072 | **3** | **9** |

!!! tip "四步定容流程——把它说出来"
    面对「模型 X 跑在硬件 Y 上，上下文 Z 时能并发多少？」：
    **(1)** $\text{KV}_{\text{tok}} = 2 \cdot n_L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b$。
    **(2)** 预算 $= 0.9 M_{\text{HBM}} - Pw - R$。
    **(3)** $B_{\max} = \text{预算} / (\text{KV}_{\text{tok}} \cdot Z)$。
    **(4)** 再对照**另外两个**天花板做合理性检查：`max_num_seqs`，以及 ITL 触碰 SLO 时的 batch size（笔记 2 §2.1）。真正的约束是三者中最小的那个，**说出是哪一个在约束**才是真正的答案。

### 2.3 到底是哪个天花板在起约束？

三个天花板互相竞争，而有意思的部署恰恰是「起约束的不是最显眼的那个」：

| 场景 | KV 天花板 | `max_num_seqs` | ITL SLO 天花板 | 起约束的 |
| :--- | ---: | ---: | ---: | :--- |
| 8B，2K 上下文，吞吐型任务 | 202 | 256 | — | **KV** |
| 8B，2K 上下文，20 ms ITL SLO | 202 | 256 | 约 110 | **SLO** |
| 8B，128K 上下文 | 3 | 256 | 约 50 | **KV，且极其残酷** |
| 70B，8K，30 ms ITL SLO | 157 | 256 | 约 90 | **SLO** |
| 8B，512 上下文，默认配置 | 811 | **256** | 约 400 | **`max_num_seqs`** |

最后一行是一个真实且常见的错配：在短 prompt 流量下，引擎浪费了 GPU 一半的容量，只因为一个默认序列上限比显存先起约束。这是整篇笔记里最便宜的性能收益，也是短 prompt 部署上第一个该检查的东西。

---

## 第三部分：碎片与 PagedAttention

### 3.1 分页要解决的问题

在 vLLM 之前，引擎在请求准入时就为每条序列预留一段 `max_model_len` 长度的**连续**缓冲区，因为注意力 kernel 要求 KV 连续。浪费有三重：

| 浪费类型 | 成因 | 32K 上限下一个 2K token 请求的量级 |
| :--- | :--- | ---: |
| **内部碎片** | 按最大值预留，按实际值使用 | $1 - 2048/32768 =$ **94%** |
| **预留浪费** | 为尚未生成的 token 预留槽位 | 已包含在上面 |
| **外部碎片** | 大小不一的连续缓冲区之间留下无法使用的空隙 | 额外的，取决于分配器 |

vLLM 论文测得当时的系统浪费掉 KV 显存的 60–80%，而分页之后低于 4%。用第二部分的语言重述：**分页在零硬件成本下把可达并发大约提高了四倍**——所以它带来的是阶跃而不是增量。

### 3.2 机制

整套借自虚拟内存：

```mermaid
flowchart LR
    subgraph LOGICAL ["序列 A · 逻辑 block"]
        L0["blk 0<br>tok 0–15"] --> L1["blk 1<br>tok 16–31"] --> L2["blk 2<br>tok 32–47"]
    end
    subgraph TABLE ["Block table（每序列一份）"]
        T["0 → 91<br>1 → 12<br>2 → 47"]
    end
    subgraph PHYSICAL ["HBM · 物理 block 池（不连续）"]
        P12["phys 12"]
        P47["phys 47"]
        P91["phys 91"]
        PF["… free list …"]
    end
    LOGICAL --> TABLE
    TABLE --> PHYSICAL
```

- **Block size** 在 vLLM 里默认 16 个 token。对 Llama 3 8B，一个 block 是 $16 \times 128\ \text{KiB} = 2$ MiB；54.4 GB 预算约合 26,000 个 block。
- **内部碎片被限制在每条序列一个 block 以内**——最多浪费 15 个 token 槽位，即 $\leq 2$ MiB，即在 2K 上下文下**低于 0.8%**。这就是全部收益，用数字讲清楚了。
- **注意力 kernel 把 block table 当参数传入**，按索引 gather KV block，而不是在连续内存上跨步。这就是 "PagedAttention" kernel；代价是一点间接寻址开销，历史上相对连续 kernel 约 5–15%，此后随着 FlashAttention 系列 kernel 原生支持分页而大幅收窄。
- **Block 是引用计数的**，因此共享是免费的：并行采样、beam search 和 prefix caching 全都是「让两张 block table 指向同一个物理 block」，在分叉时做写时复制。

### 3.3 它在 vLLM V1 的哪里

| 关注点 | 文件 | 符号 |
| :--- | :--- | :--- |
| 单请求分配、block table | `vllm/v1/core/kv_cache_manager.py` | `KVCacheManager.allocate_slots`、`get_computed_blocks` |
| 物理池、free list、驱逐 | `vllm/v1/core/block_pool.py` | `BlockPool`、`FreeKVCacheBlockQueue` |
| 为前缀复用做的 block 哈希 | `vllm/v1/core/kv_cache_utils.py` | `hash_block_tokens`、`BlockHash` |
| 启动期预算计算 | `vllm/v1/worker/gpu_worker.py` | `determine_available_memory` |
| 分页注意力 kernel 入口 | `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionImpl.forward` |

把 `allocate_slots` 和笔记 2 里那段调度器摘录并排读，是本套笔记里最能让人豁然开朗的一次配对：那正是「容量上限」变成「调度决策」的确切位置。

---

## 第四部分：Prefix Caching

### 4.1 机制

如果两个请求共享前缀，它们对该前缀算出的 K 和 V 完全相同。Prefix caching 让第二个请求复用第一个的 block，而不是重算。

一个 block 的身份是一条哈希链，使得它的含义是「在恰好这段历史之后、在这个位置上的这些 token」：

$$
h_i = \text{hash}(h_{i-1},\; \text{block } i \text{ 中的 token id},\; \text{extra keys})
$$

`extra_keys` 覆盖 LoRA adapter id、多模态输入、cache salt——任何会让相同 token id 产生不同 KV 的东西。Block 在写满时插入哈希表，使用期间引用计数，池耗尽时从 free 队列里按 **LRU** 驱逐。只驱逐**没有被引用**的 block，所以缓存永远不会导致抢占。

### 4.2 它买到了什么，量化版

Prefix caching 消除的是 prefill 工作量，而且**只有** prefill：

| 负载 | 共享前缀 | 总 prompt | TTFT 降幅 | ITL 变化 |
| :--- | ---: | ---: | ---: | :--- |
| 系统提示 + 短查询 | 800 | 1,000 | 约 80% | 无 |
| Few-shot 分类 | 3,000 | 3,200 | 约 94% | 无 |
| 多轮对话，第 5 轮 | 4,000 | 4,300 | 约 93% | 无 |
| 每次检索文档都不同的 RAG | 约 0 | 8,000 | 约 0% | 无 |
| 长文档 + 多个问题 | 30,000 | 30,100 | 约 99.7% | 无 |

最后两行是要随时能拿出来的。**Prefix caching 是一项流量形态优化，不是模型优化。** 在多轮对话和 agent 负载上它几乎是白捡的钱；在每次查询检索到不同文本块的 RAG 上它什么也不做，那里的解法是另一套（在文档层面缓存，或者重排 prompt 让共享部分排在前面——prefix caching 从位置 0 开始匹配，共享的**后缀**一文不值）。

### 4.3 例外：什么时候共享**确实**能帮到 decode

「ITL 无变化」那一列有一个重要例外。如果 batch 里许多序列共享一段长前缀，**cascade / shared-prefix 注意力** kernel 可以为整个 batch **只读一次**共享 KV block，而不是每条序列各读一次，然后用[笔记 6](06_attention_kernels.md) 里的 online softmax 合并规则和每条序列的私有后缀拼起来。这把 KV 流量中共享的那部分从 $O(B \cdot S_{\text{shared}})$ 降到 $O(S_{\text{shared}})$——一个货真价实的 decode 带宽收益，也是本套笔记里**唯一**能让 batching 摊薄 KV 流量的机制。它在 vLLM 和 SGLang 里以 cascade attention / shared-prefix kernel 的形式出现，值得知道，正因为它是原则 2 的例外。

---

## 第五部分：从架构上削减 KV

### 5.1 MQA 与 GQA

多头注意力给每个 query head 各自的 K 和 V。**MQA**（多查询注意力）让所有 head 共用一个 KV head。**GQA**（分组查询注意力）在中间插值：$n_{\text{kv}}$ 个组，每组服务 $G = n_q / n_{\text{kv}}$ 个 query head。

| | 相对 MHA 的 KV 缩减 | Decode 注意力强度 | 质量代价 |
| :--- | ---: | ---: | :--- |
| MHA | 1× | 1 FLOP/byte | 基线 |
| GQA-4（Llama 3 8B） | 4× | 4 | 很小；用约 5% 预训练算力的 uptraining 即可恢复 |
| GQA-8（Llama 3 70B） | 8× | 8 | 很小 |
| MQA | $n_q$×（32–64×） | 32–64 | 大规模下有可测的退化与训练不稳定——GQA 胜出的原因 |

**GQA 同时在做两件事，而大多数解释只提第一件。** 它减少 KV **字节数**（容量 → 更高并发），同时它提高 decode 注意力的**算术强度**（带宽 → 更快的步），因为现在 $G$ 个 query head 共享一次 KV 读取。**两件都说出来**，就是「描述这个特性」和「解释这个特性」的区别。

### 5.2 滑动窗口与混合注意力

Mistral 的滑动窗口注意力，以及 Gemma 系列使用的局部/全局交错，都限制某一层最多能往回看多远。对缓存的影响是**类别性的**而不是比例性的：

$$
\text{每序列 KV 字节} = \text{KV}_{\text{tok}} \times \min(S,\, W)
$$

**超过窗口之后，每序列 KV 变成常数。** 4,096 的窗口意味着一个 128K 上下文的请求和一个 4K 的请求消耗同样多 KV——32 倍的缩减——代价是这些层无法直接 attend 到窗口之外。混合设计把少数全局层和大量局部层交错，既保住长程能力，又让**平均**每 token KV 很小，这正是它们对长上下文服务特别有吸引力的原因。

### 5.3 MLA：压缩缓存，而不是压缩头

多头潜在注意力（DeepSeek-V2/V3）每 token 只缓存一个低秩 latent $c^{KV}$ 外加一小段解耦的 RoPE 分量，在使用时通过投影重建每个 head 的 K 和 V：

$$
\text{KV}_{\text{tok}}^{\text{MLA}} = n_{\text{layers}} \cdot (d_{\text{latent}} + d_{\text{rope}}) \cdot b
$$

对 DeepSeek-V3：$61 \times (512 + 64) \times 2 = 70{,}272$ 字节 $\approx 69$ KiB/token，而其 MHA 等价形状约为 3.8 MiB/token——约 **57 倍**。

注意它与 GQA 在结构上的不同：**前面没有那个 2**，因为一个 latent 同时取代了 K 和 V。而且二阶效应和一阶同样重要：使用时重建每 head K/V 的那些投影是「额外的 FLOPs，作用在小得多的读取量上」，所以 **MLA 把 decode 注意力的算术强度提高了大约两个数量级**，从约 1 FLOP/byte 推向 ridge point。**MLA 花掉的正是笔记 1 证明本来就闲着的那些 FLOPs。** 这才是论证，而且它比「它省显存」强得多。

### 5.4 KV 量化：服务期的那根杆

上面那些架构选项是在预训练时定死的。你在部署期能控制的那一个，是缓存的 dtype：

| KV dtype | 每元素字节 | 8B 的 KV/token | 8K 时的并发 | Decode 的 KV 流量 |
| :--- | ---: | ---: | ---: | ---: |
| bf16/fp16 | 2 | 128 KiB | 50 | 1× |
| **fp8 (e4m3)** | 1 | 64 KiB | **101** | 0.5× |
| int4（分组） | 0.5 + scale | 约 36 KiB | 约 180 | 约 0.28× |

在 Hopper 及以后，转换有硬件支持，FP8 KV cache 接近于白送的并发翻倍。它的代价是精度，而且集中在你最不希望它出现的地方——长上下文、检索类任务——因为老的缓存 key 上的误差会在很多次注意力计算中累积。[笔记 5](05_quantization.md) 讲怎么正确地评估这件事。

---

## 第六部分：我的基准里「上下文窗口」这一轴到底做了什么

我那三套服务配置在 batch size 和上下文窗口上不同。第二部分让上下文窗口这一轴变得可量化——但有一个很大的前提必须先说。

### 6.1 前提：配置的上下文不等于消耗的上下文

在 vLLM 系的引擎里，KV 池是在启动时由 `gpu_memory_utilization` 定尺寸的，**与 `max_model_len` 无关**。所以调大配置的上下文窗口不会缩小池子，调小也不会撑大它。配置窗口改变的是：

1. **单个**请求最多能消耗多少，
2. 长请求是否被准入，
3. 一些 profiling 与 CUDA graph 捕获的启发式。

**真正的 KV 消耗由流量里的 prompt 和输出长度驱动，而不是由配置驱动。** 如果我那三套配置是用同一套 prompt 分布压的，那么上下文窗口这一轴在稳态下什么也没动——这本身就足以解释该轴上的平坦结果，而且和 CPU pinning 那个问题完全无关。

### 6.2 如果 prompt 长度确实随配置窗口一起放大了

那么效应很大而且可精确预测——并发按 $1/S$ 缩放：

| 配置 / 实际使用的上下文 | $B_{\max}$（8B 级，约 54 GB 预算） | 相对吞吐 | 相对单 token 成本 |
| ---: | ---: | ---: | ---: |
| 2,048 | 202 | 1.00× | 1.00× |
| 8,192 | 50 | 约 0.25× | 约 4.0× |
| 32,768 | 12 | 约 0.06× | 约 17× |

在天花板处吞吐**恰好**按 $1/S$ 下降：无论如何 KV 预算都被吃满，所以单步耗时不变、变的只是序列数。单 token 成本相应上升（[笔记 11](11_cost_modeling.md)）。

### 6.3 本可以一锤定音的那次测量

有一个计数器能区分上面所有假设：**KV cache 利用率**（`vllm:gpu_cache_usage_perc` 或等价物），加上抢占计数器。

- 缓存利用率贴近 100% 且抢占上升 → 受 KV 约束；上下文这一轴是真实且起作用的。
- 三套配置的缓存利用率都停在 30% → 上下文这一轴从未被触发，真正的约束是 `max_num_seqs` 或施加的负载。

把这一条时间序列和 TTFT、ITL 一起记录下来，就能把一份含糊的网格变成一份可归因的网格。这是我第一个会加进测试框架的东西。

!!! quote "把这段说出来"
    KV cache 是每序列每 token $2 \cdot n_{\text{layers}} \cdot n_{\text{kv heads}} \cdot d_{\text{head}}$ 字节——Llama 3 8B 是 128 KiB，70B 是 320 KiB。在跑 8B 的 80 GB H100 上，权重占 16 GB，剩下约 54 GB 的 KV 预算在 2K 上下文下能买到 202 条并发序列，而在 128K 下只有 3 条，因为并发按 $1/S$ 缩放。这就是为什么卡住并发的是 KV 而不是权重，也是 PagedAttention 为什么重要：按 `max_model_len` 给每条序列预留会浪费掉 60–80% 的缓存，而 16 token 的 block 把浪费限制在每条序列一个 block 以内。GQA 和 MLA 从架构侧攻击同一个常数，其中 MLA 尤其把 decode 注意力的算术强度提高了两个数量级，所以它既是容量优化、也同样是带宽优化。

---

## 常见追问

**1. 算一下 8×H100 上 Llama 3 70B 在 8K 上下文时的最大 batch。**
$\text{KV}_{\text{tok}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ B = 320 KiB。预算 $= 640 \times 0.9 - 141.2 - 12 \approx 423$ GB。8K 时每序列 $320\ \text{KiB} \times 8192 = 2.68$ GB，所以 $B_{\max} \approx 157$。然后检查另外两个天花板——`max_num_seqs`（默认 256，不起约束）和 ITL SLO：batch 157 时每卡每步要读 $17.65 + 42$ GB，超出 30 ms SLO 允许的量，所以**起约束的是 SLO，大约在 batch 90，而不是显存**。**说出是哪个天花板在约束**才是答案；算术只是到达那里的方式。

**2. 为什么卡住并发的是 KV cache 而不是权重？**
权重只付一次：8B 模型 16.1 GB，占 H100 的 20%。KV 按「每序列每 token」付费，随「并发 × 上下文」无界增长。2K 上下文下，第 202 条序列已经消耗了 54 GB 的 KV，而权重始终是那 16 GB。唯一由权重主导的区间是「很大的模型跑在很少的硬件上」——70B 跑在 2×H100 上只剩约 19 GB KV 预算，8K 时约 7 条序列——而那个区间恰恰是你该加张量并行的时候，TP 会把每卡权重除掉，把 KV 预算还回来。

**3. PagedAttention 相对连续 KV 布局的实际开销是多少？**
Kernel 要付一次间接寻址：读 block table、gather 不连续的 block，历史上相对理想的连续 kernel 约 5–15%，此后随着 FlashAttention 系列 kernel 原生支持分页而收窄。这点开销轻松被赚回——收回 60–80% 被浪费的显存会成倍提高可达 batch size，而吞吐随 batch 增长远比 15% 快得多。这笔交易是「用很小的常数因子 kernel 成本换很大的容量收益」，只要显存是起约束的那一项，它就是对的交易。在 batch 1 下它就是错的交易——这也说明它是一项**服务**优化，而不是通用优化。

**4. Prefix caching 在基准里给了 90% 的 TTFT 降幅，生产上却毫无效果，为什么？**
几乎肯定是命中率。基准重放同一批 prompt；生产有流量多样性，而 LRU 池是有限的——54 GB 预算、128 KiB/token，你只能存下约 44 万 token 的前缀，也就是几百段对话，不是几十万段。先看命中率指标。第二个候选原因：共享内容不是**前缀**。匹配从位置 0 开始，所以放在用户内容**之后**的共享系统提示对缓存是不可见的。第三：`extra_keys` 分叉——不同 LoRA adapter 或多模态输入会让相同 token id 产生不同哈希。

**5. 什么时候你**不会**开启 prefix caching？**
命中率接近零、且显存是起约束的那一项时，因为缓存的 block 占着本可以装活跃序列的池空间。实践中驱逐策略让这几乎无害——没有引用的 block 会按需被驱逐，所以缓存永远不会导致抢占——这也是它在 vLLM V1 里默认开启的原因。更现实的关闭理由偏向正确性：在多租户部署里，共享缓存是一条跨请求侧信道，除非按租户加 key。`cache_salt` 存在的意义正在于此，在偏安全的对话里主动提到它是一个很好的信号。

**6. FP8 KV cache 能让吞吐翻倍吗？**
它在固定上下文下让**并发**翻倍，并把 decode step 的 KV 项减半。这是否让吞吐翻倍，取决于哪一项本来占主导。2K 上下文、batch 32 时，KV 是 8.6 GB 而权重是 16.1 GB，把 KV 减半只让单步耗时降约 21%——有意义，但不是翻倍。而在 32K 上下文下，KV 是权重项的好几倍，收益逼近 2×，并发增益还会叠加上去。**FP8 KV 是一项长上下文优化**，不指明上下文长度就报一个加速倍数，是要避免的错误。

**7. 一个 671B 的 MLA 模型 KV cache 比 8B 的 Llama 还小，这怎么可能？代价是什么？**
KV 大小取决于「层数 × KV 头维度 × 2」，而不取决于参数量——而 MLA 用一个共享的低秩 latent 取代了每 head 的 K 和 V，于是那个 2 连同头的重数一起消失了：61 层 × 576 维 × 2 字节 ≈ 69 KiB/token。代价是使用时重建每 head K/V 的额外投影 FLOPs，加上复杂得多的注意力 kernel 和一条解耦的 RoPE 路径。两项代价都落在计算上，而 decode 的计算是过剩的，所以在 memory-bound 区间里这笔交易接近免费——这也正是 MLA 为什么是**提高 decode 注意力强度**，而不只是**缩小缓存**。

**8. 你的 GPU 报告 KV cache 利用率 95%。这是好事还是坏事？**
单看它是有歧义的，所以这是个好问题。高利用率 + 零抢占 + 空等待队列，意味着你在高效使用池子——好事。高利用率**加上** `num_preemptions_total` 在上升，意味着你在颠簸：请求被逐出又被重算，烧掉 prefill 算力并制造 TTFT 断崖。能区分二者的测量是**抢占计数器**，不是利用率仪表。如果确实在颠簸，按代价从低到高的杠杆是：FP8 KV cache（白送 2× 容量）、降低 `max_num_seqs`（用吞吐换稳定）、在**请求侧**收紧 `max_model_len`、或者加卡。
