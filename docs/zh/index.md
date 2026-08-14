# LLM 推理优化：问题陈述与课程大纲

一张 H100 每秒大约能做 989 万亿次 bf16 浮点运算，同时能以每秒 3.35 TB 的速度读自己的显存。两个数一除，就得到了解释后面几乎所有内容的那个数字：**每字节 295 次浮点运算**。喂给这张芯片的活儿，如果「算术量 / 数据搬运量」低于这个比值，张量核心就会闲着，而访存系统满负荷运转；如果高于它，访存系统闲着，张量核心吃满。

而 Transformer 推理会在**同一个请求内部**交替地做这两件事。

处理一个 2000 token 的 prompt，是用「一次权重读取」换来「2000 个 token 的算术量」，强度约 2000，稳稳地 compute-bound。而生成下一个 token，是用**同样一次完整的权重读取**换来「1 个 token 的算术量」，强度约 1，灾难性地 memory-bound。把 32 个请求 batch 到一起，强度变成约 32——仍然比 ridge point 低九倍，仍然有大约 89% 的算力闲置。

这就是本笔记的全部主题。**Prefill 和 Decode 是两台恰好共用一张芯片的、不同的机器。** 这里几乎每一项技术——continuous batching、chunked prefill、PagedAttention、GQA、FP8、投机解码、prefill/decode 分离——都是对其中某一台机器的回应，而且有好几项是在直接牺牲另一台。

写这套笔记的目标，是让我面对*「这个部署的 TTFT 太高了，你会去看什么？」*这类问题时，交出的是一条推理链，而不是一串名词。

!!! info "溯源与诚实性约定"
    硬件数字取自厂商 spec sheet 的**稠密**（非稀疏）算力，并在正文中标注出处；真实 kernel 通常只能跑到其中的 60–80%，而这个差距本身就是一个诊断信号。引擎内部实现描述的是 **vLLM V1** 引擎在 v0.9–v0.10 时的源码布局——由于路径会随版本移动，本笔记在给出文件路径的同时也给出符号名。凡是依赖硬件或版本的数字，都会明确标出并给一个区间，而不是含糊带过。

---

## 第一部分：四条组织原则

四个想法生成了本笔记里几乎所有结论。如果只记住这四条，其余大部分都可以在白板上现推。

```mermaid
flowchart TD
    A["⚡ 推理性能"] --> B["原则 1<br>算术强度 ≈<br>一次 forward 里的 token 数"]
    A --> C["原则 2<br>Batching 摊薄的是权重，<br>永远摊不薄 KV cache"]
    A --> D["原则 3<br>容量决定并发数，<br>带宽决定速度"]
    A --> E["原则 4<br>TTFT、ITL、吞吐、成本<br>是四个不同的目标"]

    B --> B1["prefill ≈ 2000 → compute-bound<br>decode ≈ batch size → memory-bound<br>H100 的 ridge point ≈ 295"]
    C --> C1["权重：每步只读一次<br>KV cache：每条序列各读一份<br>→ 长上下文会击穿 batching"]
    D --> D1["HBM 容量 − 权重 = KV 预算<br>KV 预算 ÷ 单序列 KV = 最大并发"]
    E --> E1["batch 变大：吞吐 ↑，ITL ↑<br>chunked prefill：TTFT 略 ↑，ITL ↓<br>每个旋钮都是交易，不是白赚"]
```

### 原则 1：算术强度约等于一次 forward 里的 token 数

对于主导 Transformer 计算量的权重矩阵乘法，一次处理 $N$ 个 token 的 forward 大约执行 $2PN$ 次 FLOP，而权重搬运量是 $P \cdot w$ 字节（$P$ 是参数量，$w$ 是每个权重的字节数）。算术强度为

$$
I = \frac{2PN}{P \cdot w} = \frac{2N}{w}
$$

**参数量被约掉了。** 在 bf16 下（$w = 2$）它塌缩成 $I \approx N$：**一次 forward 的算术强度，在二倍误差以内，就等于这次 forward 里的 token 数。** Prefill 一次塞进去几千个 token；Decode 每条序列只有一个 token，所以 $N$ 就等于 batch size。同样的权重、同样的 kernel、同样的芯片，在唯一重要的那个变量上差了两个数量级。[笔记 1](01_prefill_vs_decode.md) 会严格推导这一点，并配上真实的 roofline 数字。

### 原则 2：Batching 摊薄的是权重，永远摊不薄 KV cache

把 batch size 从 1 提到 64，权重搬运量**一点都不增加**——同一份权重服务了这一步里的每一条序列。这就是为什么 decode 吞吐随 batch 增长看起来几乎是白赚的。但每条序列拥有**私有的** KV cache，所以 KV 流量随 batch size 和上下文长度线性增长。超过某个点之后，KV 项开始主导单步耗时，batching 就不再买得到吞吐了。

对 8K 上下文的 Llama 3 8B 来说，KV 流量在 batch 约等于 **15** 时超过权重流量；对 32K 上下文的 Llama 3 70B，这个交叉点在 batch 约 **13**。长上下文服务的一切都由这个交叉点推出，这也是为什么 GQA、MLA 和 KV cache 量化本质上是**带宽优化**，而不只是容量优化（[笔记 3](03_kv_cache.md)、[笔记 5](05_quantization.md)）。

### 原则 3：容量决定并发数，带宽决定速度

HBM 的两个不同属性支配两件不同的事，把它们搞混是最常见的诊断错误。

- **容量**（GB）决定*你能同时装下多少条序列*：`(HBM × utilization − 权重) ÷ 每序列 KV 字节数`。超了之后调度器会抢占或排队，表现为 **TTFT 断崖**，而不是「出 token 变慢」。
- **带宽**（TB/s）决定*每个 decode step 跑多快*。它和有多少条序列在等待完全无关。

一个部署完全可能同时处于「容量吃紧」和「带宽空闲」两种状态，而这两件事的解法互不相干。[笔记 4](04_diagnostic_playbook.md) 的整个结构，就是围绕「怎么用你实际能看到的指标把这两者区分开」来组织的。

### 原则 4：不存在单一的「性能」数字

TTFT、inter-token latency、吞吐、单 token 成本，是四个会在同一个旋钮下朝不同方向移动的目标——有时甚至完全相反。

| 旋钮 | TTFT | ITL | 吞吐 | 单 token 成本 |
| :--- | :--- | :--- | :--- | :--- |
| 更大的 batch | ↑ 变差 | ↑ 变差 | ↑ 变好 | ↓ 变好 |
| Chunked prefill | ↑ 略微变差 | ↓ 变好 | ≈ 持平 | ≈ 持平 |
| FP8 权重+激活 | ↓ 变好 | ↓ 变好 | ↑ 变好 | ↓ 变好 |
| INT4 仅权重量化 | 小 batch 下 ↓ 变好 | 小 batch 下 ↓ 变好 | 大 batch 下 **↓ 变差** | 取决于 batch |
| 投机解码 | ≈ 持平 | 小 batch 下 ↓ 变好 | 大 batch 下 **↓ 变差** | 取决于 batch |
| Prefix caching | 有共享前缀时 ↓↓ 大幅变好 | ≈ 持平 | ↑ 变好 | ↓ 变好 |
| 更高的张量并行度 | ↓ 变好 | ↓ 变好 | ↑ 次线性 | ↑ **变差** |

最后两行是面试里最常展开的地方，因为它们正是「它更快，所以用它」这种朴素答案会出错的地方。[笔记 5](05_quantization.md)、[笔记 7](07_parallelism.md)、[笔记 8](08_speculative_decoding.md) 各自把大半篇幅花在那个交叉点上。

---

## 第二部分：请求生命周期，并在每一段标出瓶颈

当有人扔给你一个延迟投诉时，脑子里应该浮现的就是这张图。每个方框都是时间可能花掉的地方，而每个地方的解法都不一样。

```mermaid
flowchart TD
    REQ["请求到达"] --> TOK["Tokenization<br><i>host CPU · µs–ms</i>"]
    TOK --> QUEUE["调度器队列<br><i>等待 KV block + token 预算</i>"]
    QUEUE --> PFX{"Prefix cache 命中？"}
    PFX -->|命中| PART["跳过已缓存的 block<br><i>TTFT 只正比于未缓存的 token</i>"]
    PFX -->|未命中| PART
    PART --> PREFILL["<b>Prefill</b><br>compute-bound · 注意力 O(S²)<br><i>决定 TTFT</i>"]
    PREFILL --> DEC["<b>Decode step</b><br>memory-bound · 读全部权重 + 全部 KV<br><i>决定 ITL</i>"]
    DEC -->|"未遇到 EOS"| DEC
    DEC --> DONE["Detokenize · 流式输出"]

    QUEUE -.->|"KV 耗尽"| PREEMPT["抢占 / 重算<br><i>TTFT 断崖，ITL 尖刺</i>"]
    PREEMPT -.-> QUEUE
```

这张图让两件被文字叙述掩盖的事情变得显然：

1. **TTFT 首先是一个排队指标，其次才是一个计算指标。** 在有负载的情况下，prefill kernel 通常只占 TTFT 的较小一半。一旦服务器繁忙，等待 KV block、等待 token 预算里的名额，就会主导 TTFT——所以回答「TTFT 高」的正确顺序是**先看队列深度和抢占计数器**，而不是先看 GPU。
2. **ITL 是一个逐步（per-step）属性，不乘任何东西。** batch 里每一个 decode step 都付同一份权重读取成本，因此 batch 里**一条**长上下文序列会拖慢其中**所有**其他序列。公平性和延迟隔离，本质上是伪装成调度问题的显存带宽问题。

---

## 第三部分：课程结构

| 笔记 | 文件名 | 关键主题 |
| :--- | :--- | :--- |
| **[1. Prefill 与 Decode](01_prefill_vs_decode.md)** | [`01_prefill_vs_decode.md`](01_prefill_vs_decode.md) | 推导算术强度；用 H100/H200/A100/TPU 真实数字画 roofline；为什么 TTFT 和 ITL 的解法互相对立；「浪费掉的 FLOPs」论证如何为投机解码奠基 |
| **[2. 批处理](02_batching.md)** | [`02_batching.md`](02_batching.md) | Static → continuous → chunked prefill；带数字的吞吐/延迟曲面；队头阻塞；逐行读 vLLM V1 调度器循环；我那三套服务配置到底在采样什么曲线 |
| **[3. KV Cache](03_kv_cache.md)** | [`03_kv_cache.md`](03_kv_cache.md) | 推导容量公式并套到 8B/70B/MLA 上；最大并发的算术；碎片与 PagedAttention；prefix caching；把 MQA/GQA/MLA 的节省量算出来 |
| **[4. 诊断手册](04_diagnostic_playbook.md)** | [`04_diagnostic_playbook.md`](04_diagnostic_playbook.md) | TTFT 高、ITL 高、吞吐低、成本高的四棵决策树——每个叶子都配「用什么测量确认」和「这个修法的代价」。这是面试当天早上要重读的一篇 |
| **[5. 量化](05_quantization.md)** | [`05_quantization.md`](05_quantization.md) | 仅权重 / 权重+激活 / KV cache 量化；为什么 decode 的收益是带宽而不是 FLOPs；INT4 在大 batch 下的反转；能真正抓到回归的质量评估方法 |
| **[6. 注意力内核](06_attention_kernels.md)** | [`06_attention_kernels.md`](06_attention_kernels.md) | 推导 online softmax 并给出数值稳定性论证；FlashAttention 的 IO 复杂度；为什么它不是 FLOP 优化；PagedAttention 在目的上有何不同；decode 阶段的 kernel 变体 |
| **[7. 并行策略](07_parallelism.md)** | [`07_parallelism.md`](07_parallelism.md) | TP / PP / EP；算出每个 decode step 的集合通信量；为什么 TP 是延迟场景的默认选择、它在哪里不再 scale；单机边界以及越过它之后什么会坏掉 |
| **[8. 投机解码](08_speculative_decoding.md)** | [`08_speculative_decoding.md`](08_speculative_decoding.md) | 接受率数学；每个 verify step 的期望 token 数；为什么它成立的前提正是 decode 在浪费 FLOPs；它在多大 batch 下彻底不划算 |
| **[9. 机密计算](09_confidential_computing.md)** | [`09_confidential_computing.md`](09_confidential_computing.md) | CC 的开销落在哪：内存加密、bounce buffer、启动时 attestation；为什么稳态 decode 几乎不受影响而模型加载受影响很大；对我那个 CPU pinning 空结果的压力测试，包括原假设不完整的地方 |
| **[10. 分离式服务](10_disaggregated_serving.md)** | [`10_disaggregated_serving.md`](10_disaggregated_serving.md) | 为什么拆分两个阶段直接由笔记 1 推出；算出 KV 传输代价；逐层重叠；P:D 比例；什么时候 chunked prefill 才是更好的答案 |
| **[11. 成本建模](11_cost_modeling.md)** | [`11_cost_modeling.md`](11_cost_modeling.md) | 把百万 token 成本写成利用率、batch、量化、加速卡选型的函数；8B 与 70B 的完整算例；当任务是「降低服务成本」时该拉哪根杆 |
| **[12. 动手实验](12_hands_on_lab.md)** | [`12_hands_on_lab.md`](12_hands_on_lab.md) | 一套可直接跑的单卡流程，复现笔记 1–3 中断言的曲线，含命令与待填写的结果表 |
| **[附录 A：数字](appendix_numbers.md)** | [`appendix_numbers.md`](appendix_numbers.md) | 值得背下来的硬件、模型与公式常数，压缩在一页里 |
| **[附录 B：清单](appendix_interview_checklist.md)** | [`appendix_interview_checklist.md`](appendix_interview_checklist.md) | 面试就绪清单，每一条都附一份答案骨架 |
| **[附录 C：阅读清单](appendix_reading_list.md)** | [`appendix_reading_list.md`](appendix_reading_list.md) | 带注解的一手资料——论文与源码文件，按有用程度排序 |

---

## 第四部分：怎么读这套笔记

每篇笔记都刻意用同一种方式搭建：

1. **先算术。** 从物理量——搬运了多少字节、执行了多少 FLOP——推出一个公式，然后才引入任何机制的名字。
2. **在真实模型上做算例。** Llama 3 8B 和 Llama 3 70B 会贯穿全篇，好让这些数字累积成直觉，而不是每篇重新开始。
3. **落到实现。** 给出 vLLM 或 SGLang 里具体的文件与符号名，让机制是可以**读**的，而不是只能**信**的。
4. **代价是什么。** 这个优化要付出什么，以及它在哪个区间会反转。
5. **一个「常见追问」附录。** 每篇末尾 5–8 个面试形态的问题，附书面答案。

每篇笔记还带一个 **「把这段说出来」** 方框：把该篇的核心论证压缩成两三句话——这才是被追问时答案真正需要的形态。

从[笔记 1](01_prefill_vs_decode.md) 开始。其余一切都挂在它上面。
