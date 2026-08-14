# 笔记 10：Prefill/Decode 分离式服务

如果 prefill 和 decode 是两台不同的机器（[笔记 1](01_prefill_vs_decode.md)），那么显然要问：它们为什么要跑在同一台上？分离式服务的回答是「不该」：prefill 跑一个池子，decode 跑另一个，KV cache 在两者之间传输。

论证很干净，实现不干净。本篇推导**为什么分离直接由笔记 1 推出**，算出 **KV 传输代价以及它能被隐藏的条件**，推导 **P:D 比例并展示它跨流量类型能差两个数量级**，而最重要的是说清**什么时候「单池 + chunked prefill」才是更好的答案**——这比文献里的头条数字所暗示的要频繁得多。

!!! info "溯源信息"
    机制依据 vLLM 的 `KVConnector` 接口（v0.9–v0.10）以及 DistServe / Splitwise / Mooncake 这条线的工作。那些论文的加速数字是相对**没有 chunked prefill** 的基线测的；相对一个调好的 chunked-prefill 单池，收益要小得多，第五部分会明说这一点。

---

## 第一部分：为什么它由笔记 1 推出

把两个阶段放在一起，就是把单一配置强加给两个需求相反的负载：

| | Prefill 想要 | Decode 想要 | 合置下的妥协 |
| :--- | :--- | :--- | :--- |
| 瓶颈 | FLOPs | HBM 带宽 | 两个都没优化 |
| 理想硬件 | \$/PFLOP 最优 | \$/(TB/s) 和 \$/GB 最优 | 一个 SKU 兼顾两者 |
| 理想 batch | 小——本来就 compute-bound | 大——摊薄权重 | 一个 `max_num_seqs` |
| 理想并行 | 为延迟用 TP；PP 可接受 | 为带宽用 TP | 一个 TP 度 |
| 扩容驱动量 | 输入 token 速率 | 输出 token 速率 | 一个副本数 |
| SLO | TTFT | ITL | 一个调度器同时平衡两者 |

每一行都是被迫的妥协。分离一次性去掉全部六项，这就是全部论证：

```mermaid
flowchart LR
    REQ["请求"] --> R["路由器<br><i>版本感知、<br>prefix cache 感知</i>"]
    R --> P["<b>Prefill 池</b><br>算力密集型 SKU<br>TP 按 TTFT 调<br>小 batch<br>随<b>输入</b> token 速率扩容"]
    P -->|"<b>KV cache 传输</b><br>70B 上 8K 提示 = 2.68 GB"| D["<b>Decode 池</b><br>带宽/容量密集型 SKU<br>大 batch<br>随<b>输出</b> token 速率扩容"]
    D --> OUT["流式返回客户端"]
```

尤其注意：**队头阻塞在构造上就消失了**——decode 池里永远不会有 prefill——而不是靠切分来缓解。这是一个质的差别，也是支持分离最强的技术论断。

---

## 第二部分：KV 传输代价

### 2.1 多少数据

Prefill 产出整个 prompt 的 KV cache，而它必须全部送到 decode 实例：

$$
\text{传输字节} = \text{KV}_{\text{tok}} \times S_{\text{in}}
$$

| 模型 | 2K 提示 | 8K 提示 | 32K 提示 |
| :--- | ---: | ---: | ---: |
| Llama 3 8B | 256 MiB | 1.0 GiB | 4.0 GiB |
| Llama 3 70B | 640 MiB | **2.5 GiB** | 10 GiB |
| DeepSeek-V3 (MLA) | 137 MiB | 550 MiB | 2.2 GiB |

MLA 那一行值得停一下：**MLA 缩减 KV 传输的倍数，和它缩减 KV 存储的倍数一样是约 57 倍**，这让 MLA 模型的分离部署便宜得多。**架构和服务拓扑不是两个独立的选择。**

### 2.2 要花多久

| 网络 | 有效带宽 | 2.5 GiB（70B，8K） |
| :--- | ---: | ---: |
| NVLink（同机） | 约 450 GB/s | **6 ms** |
| 800 Gbps IB / RoCE | 约 100 GB/s | 27 ms |
| 400 Gbps IB / RoCE | 约 50 GB/s | **54 ms** |
| 100 GbE | 约 12 GB/s | 224 ms |
| 25 GbE | 约 3 GB/s | **895 ms** |

而 prefill 本身耗时约 292 ms（8×H100 上 70B 的 8K，50% MFU），54 ms 的传输是 18% 的退化——可以忍但不免费；而 25 GbE 上的 895 ms 是致命的。**分离是一种依赖网络的架构**，而「两个池子之间的互联是什么？」是对任何采用它的提案该问的第一个问题。

### 2.3 逐层重叠，以及它奏效的条件

传输不必等到 prefill 之后。第 $\ell$ 层的 KV 在该层算完的那一刻就定稿了，所以它可以在第 $\ell{+}1 \dots N$ 层还在跑的时候就发出去。80 层的话，只有最后一层的 KV 暴露在外。

完全隐藏的条件是「传输时间 < 计算时间」。把两者写出来，**prompt 长度被约掉了**：

$$
R = \frac{T_{\text{transfer}}}{T_{\text{prefill}}}
= \frac{\text{KV}_{\text{tok}} \cdot S / \beta_{\text{net}}}{2PS / \pi_{\text{eff}}}
= \frac{\text{KV}_{\text{tok}} \cdot \pi_{\text{eff}}}{2P \cdot \beta_{\text{net}}}
$$

$R < 1$ 意味着对**任意**长度的 prompt，传输都能完全藏在计算背后。

| 配置 | $\text{KV}_{\text{tok}}$ | $\pi_{\text{eff}}$ | $\beta_{\text{net}}$ | $R$ | 能藏住吗？ |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 70B，8×H100，400G IB | 320 KiB | 3.96 PFLOP/s | 50 GB/s | **0.18** | ✓ 很宽裕 |
| 8B，1×H100，400G IB | 128 KiB | 0.49 PFLOP/s | 50 GB/s | **0.08** | ✓ |
| 70B，8×H100，25 GbE | 320 KiB | 3.96 PFLOP/s | 3 GB/s | **3.06** | ✗ 传输占主导 |
| 70B，8×H100，NVLink | 320 KiB | 3.96 PFLOP/s | 450 GB/s | 0.02 | ✓ 轻松 |

$R$ 与 prompt 长度无关，这是一个真正有用的结论：**你可以只凭模型维度和硬件，就判断分离在某个网络上是否可行，而不需要知道流量长什么样。** 这是在开始任何运维工作之前该做的那次计算。

逐层重叠去不掉的二阶成本：接收侧必须在传输开始前就分配好 KV block（因此 decode 池的容量会闸住 prefill 的准入），而最后一层加握手是暴露的。在好网络上留 5–15 ms 不可避免的开销。

---

## 第三部分：P:D 比例

### 3.1 推导

每个池在各自的「货币」上都有一个特征吞吐：

$$
\text{prefill 池：} \frac{\pi_{\text{eff}}}{2P} \ \text{输入 token/s}
\qquad
\text{decode 池：} \frac{B}{T_{\text{step}}} \ \text{输出 token/s}
$$

8×H100 上的 70B、50% MFU：prefill 约 **28,000 输入 tok/s** 每实例。Decode 在 $B = 128$、8K 上下文下：每卡每步 60.6 GB ÷ 2.345 TB/s（70% MBU）≈ 25.8 ms → 每实例 **4,950 输出 tok/s**。

若流量的输入:输出 token 比为 $r = S_{\text{in}} / N_{\text{out}}$：

$$
\frac{P}{D} = r \times \frac{4{,}950}{28{,}000} = 0.18\,r
$$

### 3.2 它横跨两个数量级

| 负载 | $S_{\text{in}}$ | $N_{\text{out}}$ | $r$ | **P : D** |
| :--- | ---: | ---: | ---: | :--- |
| 聊天 | 1,000 | 500 | 2 | **1 : 3** |
| Agent / 工具调用 | 4,000 | 200 | 20 | **7 : 2** |
| RAG 问答 | 8,000 | 200 | 40 | **7 : 1** |
| 文档摘要 | 30,000 | 300 | 100 | **18 : 1** |
| 创意生成 | 200 | 2,000 | 0.1 | **1 : 57** |

**两个极端之间差 1000 倍。** 没有任何单一的合置配置能同时适配其中多于一种，而且这个比例还会随一天中流量构成的变化而移动。**这**才是支持分离最有力的实践论证——不是原始速度，而是**通过独立伸缩两个池子来追踪一个移动的最优点**的能力。这也正是激发 `DisaggregatedSet` 式编排的那个需求：两个形状不同的组独立伸缩，但必须齐步滚动。

---

## 第四部分：分离的代价

| 代价 | 细节 | 缓解 |
| :--- | :--- | :--- |
| **KV 传输** | 70B 上每个 8K 请求 2.68 GB；400G IB 上 54 ms | 逐层重叠；MLA/GQA；FP8 KV |
| **对网络的要求** | $R < 1$ 需要 RDMA 级网络 | 承诺之前先算 $R$ |
| **版本耦合** | Prefill 和 decode 必须在模型版本、KV 布局、量化上一致。只滚其中一个是**正确性 bug**，不是性能问题 | 版本感知路由；协同滚动 |
| **路由复杂度** | 路由器必须配对 P 和 D、遵守版本、并保持 prefix cache 局部性 | llm-d、Dynamo、Mooncake 式路由器 |
| **Prefix caching 变难** | 缓存的前缀住在 prefill 池里；命中取决于把同一前缀路由到同一实例 | 前缀感知路由；共享 KV 存储（LMCache） |
| **要运维两套机队** | 独立的伸缩、监控、容量规划、故障域 | 更高的运维门槛 |
| **Decode 容量闸住 prefill** | 传输前接收方必须先分配好 block | 从 D 到 P 的背压 |

版本耦合那一行把这件事从性能话题升级成了正确性话题，值得明确说出来：**prefill 服务器把 KV cache 交给 decode 服务器，两者必须在布局、量化和模型版本上一致。只滚其中一个，产生的是错误输出，不是慢的输出。** 这就是为什么编排上的答案是「对两个耦合的组做协同的、版本感知的滚动」，而不是两个独立的 Deployment。

---

## 第五部分：什么时候 Chunked Prefill 才是更好的答案

诚实的对比——论文的头条数字不会告诉你这个：

| | 单池 + chunked prefill | 分离 |
| :--- | :--- | :--- |
| 消除队头阻塞 | 大部分——ITL 有界地隆起 | **彻底——在构造上** |
| P:D 独立伸缩 | ✗ | **✓——真正的收益** |
| 两阶段用异构硬件 | ✗ | ✓ |
| KV 传输代价 | **无** | 6–54 ms，网络慢则致命 |
| Prefix caching | 直截了当 | 需要前缀感知路由 |
| 运维复杂度 | **一套机队** | 两套耦合机队 + 路由器 |
| 滚动带来的正确性风险 | 无 | 版本耦合 |
| 划算的部署规模 | 任意 | **大规模** |

DistServe 和 Splitwise 报告了很大的 goodput 收益——DistServe 的口径最高约 4×——但那些是相对**没有** chunked prefill 的基线，那里单个长 prefill 会阻塞整个 decode batch。相对一个调好的、带 chunked prefill 的单池，现实收益更接近 **1.2–1.5×**，而且主要来自独立伸缩和硬件专用化，而不是来自消除队头阻塞。

所以决策规则是：

```mermaid
flowchart TD
    A["在考虑分离"] --> B{"chunked prefill<br>已经调好了吗？"}
    B -->|没有| B1["<b>先做那个。</b><br>大部分 ITL 收益，<br>零基础设施成本"]
    B -->|调好了| C{"算 R = KV_tok·π/(2P·β_net)<br>R &lt; 1 吗？"}
    C -->|否| C1["<b>网络太慢。</b><br>修网络，或者别做"]
    C -->|是| D{"P:D 比例是否<br>远离 1，或在移动？"}
    D -->|否| D1["<b>收益很小。</b><br>复杂度赚不回来"]
    D -->|是| E{"规模是否大到<br>两个池子各自<br>都有意义？"}
    E -->|否| E1["<b>太小了。</b><br>固定开销占主导"]
    E -->|是| F["<b>做分离。</b><br>为版本感知路由和<br>协同滚动留预算"]
```

**「你先把 chunked prefill 调好了吗？」才是正确的第一个问题**，而做那个提问的人——而不是那个提出时髦架构的人——才是更好的信号。

---

## 第六部分：实现

| 层次 | 选项 | 说明 |
| :--- | :--- | :--- |
| vLLM 里的 KV 传输 | `KVConnectorBase_V1` 的各实现 | `vllm/distributed/kv_transfer/` |
| RDMA 传输层 | NIXL | 目前高性能 P→D 的默认选择 |
| KV 存储 / 卸载 | LMCache | 增加跨实例与 CPU/磁盘层级 |
| 全栈 | llm-d、NVIDIA Dynamo、Mooncake | 路由器 + P/D 池 + KV 存储 |
| 编排 | LeaderWorkerSet + DisaggregatedSet | 两个形状不同、版本耦合的组 |

```bash
# Prefill 实例
vllm serve meta-llama/Llama-3.1-70B-Instruct --port 8100 \
  --tensor-parallel-size 8 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'

# Decode 实例
vllm serve meta-llama/Llama-3.1-70B-Instruct --port 8200 \
  --tensor-parallel-size 8 --max-num-seqs 256 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
```

编排上的需求——两个形状不同的组，独立伸缩但齐步滚动，并且路由要版本感知以保证一个请求的 prefill 和 decode 落在同一版本上——正是 `DisaggregatedSet` 被设计出来表达的东西，也是它为什么「每个角色每个版本各创建一个 LeaderWorkerSet」而不是复用单一滚动机制。这就是从本套笔记通往我那套 LWS 笔记的直接桥梁。

!!! quote "把这段说出来"
    分离直接源自「prefill 和 decode 受不同资源约束」：一个池按 FLOPs 和 TTFT 定尺寸，另一个按带宽和 ITL，各有自己的 batch size、并行度、硬件和副本数——而且队头阻塞在构造上就消失了，因为 decode 池里永远不会有 prefill。代价是把 KV cache 搬过去：70B 上 8K 提示是 2.68 GB，在 400 Gbps InfiniBand 上是 54 ms。这可以通过「prefill 边算边逐层传」来隐藏，条件是 $R = \text{KV}_{\text{tok}} \pi / (2P \beta_{\text{net}}) < 1$，该配置下是 0.18，而且——很有用地——与 prompt 长度无关。真正的回报是独立伸缩：最优的 prefill:decode 比在聊天场景约 1:3、在摘要场景约 18:1，1000 倍的跨度，没有任何合置配置能追得上。但我会**先**调 chunked prefill，因为它以零基础设施成本拿到大部分延迟收益，而相对一个调好的单池，诚实的收益更接近 1.2–1.5×，而不是相对非切分基线测出的那个 4×。

---

## 常见追问

**1. 为什么要把 prefill 和 decode 分开？**
因为它们受不同资源约束，合置时每个旋钮都是妥协：prefill 是 compute-bound 的、想要小 batch 和算力密集的硬件，decode 是 bandwidth-bound 的、想要大 batch 和带宽密集的硬件，而它们分别随输入和输出 token 速率扩容。拆开之后每一侧都能独立定尺寸、定 batch、定并行、独立伸缩，而且是**结构性地**而非缓解性地消除了队头阻塞。代价是要在池间搬 KV cache。

**2. 算一下 Llama 3 70B 上一个 8K 提示的 KV 传输代价。**
每 token 320 KiB，8,192 个 token 就是 2.68 GB。在 400 Gbps InfiniBand（有效约 50 GB/s）上是 54 ms，而 prefill 本身约 292 ms——朴素做法下是 18% 的 TTFT 退化。让 prefill 边算边逐层传能藏掉几乎全部；完全隐藏的条件是 $R = \text{KV}_{\text{tok}}\pi_{\text{eff}} / (2P\beta_{\text{net}}) < 1$，这里是 0.18。而在 25 GbE 上 $R$ 是 2.96，分离根本不可行。

**3. 怎么定 prefill:decode 的比例？**
由流量的输入/输出 token 比和每个池在各自货币下的吞吐来定。8×H100 上的 70B prefill 实例约 28,000 输入 tok/s；batch 128、8K 上下文的 decode 实例约 4,950 输出 tok/s；所以 P:D ≈ 0.18 × (输入 token / 输出 token)。1K 进 500 出的聊天给出 1:3；30K 进 300 出的摘要给出 18:1。跨度是 1000 倍，而且随一天变化——这就是为什么**独立伸缩**而不是原始速度才是这套架构的主要理由。

**4. 什么时候 chunked prefill 才是更好的答案？**
几乎总是作为第一步，而且常常也是最后一步。它以零基础设施成本拿到大部分 ITL 收益，没有 KV 传输、没有网络要求、池间没有版本耦合、只运维一套机队。分离配得上它的复杂度，需要同时满足：部署规模大到两个池各自都有意义、网络快到 $R < 1$、且 P:D 比例远离 1 或在移动。公开的 4× 数字是相对非切分基线测的；相对调好的单池，收益更接近 1.2–1.5×。

**5. 分离式服务的正确性风险是什么？**
版本耦合。Prefill 服务器把 KV cache 交给 decode 服务器，两者必须在模型版本、KV 布局和量化上一致。只滚 prefill 池而不滚 decode 池会产生**错误输出**，不是慢输出——而 readiness probe 抓不到它。这就是为什么路由必须版本感知、滚动必须跨两池协同，也是为什么编排上的答案是「每个版本每个角色一个耦合的组」而不是两个独立的 Deployment。

**6. Prefix caching 与分离怎么互相影响？**
会变难，而且这是值得提前预判的一点。缓存的前缀住在算出它的那个 prefill 实例里，所以命中需要把同一前缀路由到同一实例——路由器必须是前缀感知的而不只是负载感知的，而这与负载均衡相冲突。替代方案是用 LMCache 之类的共享 KV 存储，让任意 prefill 实例都能命中；或者对 prompt 前缀做一致性哈希。无论哪种，都是单池不需要的额外机械。

**7. 你会给两个池子用不同的硬件吗？**
这是做分离更好的理由之一。Prefill 是 compute-bound 的，所以指标是「每 PFLOP 多少钱」；decode 是带宽和容量受限的，所以指标是「每 TB/s 多少钱」和「每 GB 多少钱」。141 GB、4.8 TB/s 的 H200 在 FLOPs 与 H100 相同的前提下是更好的 decode 卡——这对合置部署毫无意义，对 decode 池却很有价值。合置逼一个 SKU 同时服务两种画像，而那是没人会主动选的妥协。

**8. 这和多机服务拓扑怎么衔接？**
分离是把多机服务的编排需求**乘上去**，而不是取代它。每个池本身可能就跨机——机内 TP、跨机 PP——所以你需要 gang 调度和每组的 rank 身份；而现在你还额外需要两个**形状不同**的组独立伸缩但齐步滚动，加上版本感知的流量路由。这恰恰是 `DisaggregatedSet` 叠加在 LeaderWorkerSet 之上的那层需求，也是它为什么「每个角色每个版本创建一个 LWS」而不是复用单一的基于 partition 的滚动机制。
