# 笔记 1：Prefill 与 Decode——两台不同的机器

这是其余一切挂靠的那一篇。如果这里的因果模型是扎实的，推理优化的其余部分大多是推论；如果它是模糊的，其余每一篇都会退化成名词表。

结论很简单，而且一旦把算术摆在面前就再也无法忽视：**一个 Transformer 推理请求的两个阶段受不同资源约束，算术强度相差约两个数量级，因此对相反的干预做出反应。**

本篇覆盖**两个阶段的机制**、**从第一性原理推导算术强度**、**带真实加速卡数字的 roofline**、**Llama 3 8B 与 70B 的 decode step 预算算例**、**为什么注意力有自己独立的 roofline**、**为什么 TTFT 与 ITL 的修法互相对立**，以及**为 Tier 2 一半内容奠基的「浪费掉的 FLOPs」台账**。

!!! info "溯源信息"
    硬件数字取自厂商 spec sheet 的**稠密**（非稀疏）算力。模型维度取自 Llama 3 8B / 70B 公开的 `config.json`。引擎路径指 vLLM V1 引擎在 v0.9–v0.10 时的布局。

---

## 第一部分：每个阶段到底发生了什么

### 1.1 两个阶段的机制

Decoder-only Transformer 是自回归生成的。给定一个 $S$ 个 token 的 prompt，服务端先做一次大的 forward，然后做很多次极小的 forward。

```mermaid
flowchart LR
    subgraph P ["PREFILL · 一次 forward"]
        P1["S = 2048 个 token<br>一起进入"] --> P2["每个权重矩阵<br>都乘以一个<br>2048 × d 的激活矩阵"]
        P2 --> P3["全部 2048 个位置的 KV<br>写入 cache"]
        P3 --> P4["只取最后一个位置<br>的 logits"]
    end
    subgraph D ["DECODE · 每个 token 一次 forward，重复数百次"]
        D1["每条序列<br>只进入 1 个 token"] --> D2["同样的权重矩阵<br>乘以每条序列<br>1 × d 的激活向量"]
        D2 --> D3["读取整个 KV cache<br>再追加 1 个位置"]
        D3 --> D4["logits → 采样 → 重复"]
    end
    P4 -.->|"第一个 token · TTFT"| D1
    D4 -.->|"每个 token · ITL"| D1
```

结构性的不对称就在每一列中间那个方框里。**Prefill 用一个「高」的激活矩阵去乘每个权重矩阵；Decode 用每条序列一个向量去乘同一个权重矩阵。** 两种情况下从 HBM 读出来的权重是**完全一样的**，但从这次读取中榨出来的工作量不一样。

### 1.2 每个阶段各自负责的指标

| 指标 | 定义 | 由谁决定 | 主导项 |
| :--- | :--- | :--- | :--- |
| **TTFT** | 请求到达 → 吐出第一个 token | 排队 + prefill | 有负载时是排队等待；空闲时是 prefill 的 FLOPs |
| **ITL / TPOT** | 相邻两个输出 token 之间的间隔 | Decode | 每步的 HBM 流量 |
| **端到端延迟** | 到达 → 最后一个 token | 两者 | $\text{TTFT} + (N_{\text{out}} - 1) \times \text{ITL}$ |
| **吞吐** | 全部请求合计的输出 token/s | 主要是 decode | batch size ÷ 单步耗时 |
| **Goodput** | 只统计满足 SLO 的请求的吞吐 | 两者 | 生产环境真正在意的数字 |

端到端的这个分解值得刻进脑子，因为它告诉你优化力气该花在哪。对一个 prompt 1000 token、回答 500 token 的聊天请求，TTFT 可能是 60 ms、ITL 是 10 ms，于是 decode 占掉 $499 \times 10 = 4990$ ms，而整个请求 5050 ms——**占墙钟时间的 99%**。而对一个 prompt 30000 token、回答 100 token 的 RAG 摘要请求，prefill 大约占一半。*该优化哪个阶段，是流量的属性，不是模型的属性*——这也是接到一个性能任务时该问的第一个问题。

---

## 第二部分：推导算术强度

### 2.1 定义

算术强度是「执行的算术量」与「在 HBM 和芯片之间搬运的字节数」之比：

$$
I = \frac{\text{FLOPs}}{\text{从 HBM 搬运的字节数}} \quad \left[\frac{\text{FLOP}}{\text{byte}}\right]
$$

它是**操作**的属性，不是硬件的属性。硬件只贡献一个用来对比的数字——**ridge point**（脊点）$\pi / \beta$，即峰值 FLOP/s 除以峰值字节/s。低于 ridge point 你是 memory-bound，加算力毫无用处；高于它你是 compute-bound，加带宽毫无用处。

### 2.2 对 Transformer 权重矩阵的推导

取一个稠密 Transformer，$P$ 个参数，每个占 $w$ 字节。先忽略注意力（第五部分单独处理，例外情况都在那里）。

一次处理 $N$ 个 token 的 forward，会让每个参数和每个 token 恰好相乘一次，而一次乘加是 2 FLOP：

$$
\text{FLOPs} = 2PN
$$

而权重每次 forward 只需从 HBM 读一遍，与 $N$ 无关：

$$
\text{bytes} = P \cdot w
$$

于是

$$
\boxed{\;I = \frac{2PN}{P \cdot w} = \frac{2N}{w}\;}
$$

**参数量被约掉了。** 这是本篇最有用的一个事实。算术强度不取决于模型多大——7B 和 700B 在相同 token 数下强度完全相同。它只取决于**有多少个 token 搭上了同一次权重读取的顺风车**，以及权重的 dtype。

bf16 下 $w = 2$，所以 $I \approx N$；FP8 下 $w = 1$，所以 $I \approx 2N$。

### 2.3 每个阶段的 $N$ 是什么

| 阶段 | 每次 forward 的 $N$ | 典型值 | bf16 下的 $I$ |
| :--- | :--- | :--- | ---: |
| Prefill，单请求 | prompt 长度 $S$ | 512 – 32,768 | 512 – 32,768 |
| Prefill，chunked | chunk 大小 | 512 – 8,192 | 512 – 8,192 |
| Decode，batch 为 $B$ | $B$（每条序列 1 个） | 1 – 256 | 1 – 256 |
| Decode + 投机，草稿长度 $k$ | $B \times (k+1)$ | 4 – 1,280 | 4 – 1,280 |

**在 decode 阶段，算术强度*就是* batch size。** 这一句话把笔记 1 和笔记 2、5、8 连了起来：batching、量化、投机解码在机制上全都是在设法提高「每次权重读取所携带的 $N$」。

---

## 第三部分：带真实数字的 Roofline

### 3.1 当前加速卡的 ridge point

| 加速卡 | BF16 稠密 (TFLOP/s) | HBM (GB) | HBM 带宽 (TB/s) | **Ridge (FLOP/byte)** |
| :--- | ---: | ---: | ---: | ---: |
| A100 80GB SXM | 312 | 80 | 2.04 | **153** |
| L40S | 362 | 48 | 0.864 | **419** |
| H100 SXM | 989 | 80 | 3.35 | **295** |
| H200 SXM | 989 | 141 | 4.8 | **206** |
| B200（厂商口径） | ~2,250 | 192 | 8.0 | **~281** |
| TPU v5e | 197 | 16 | 0.819 | **241** |
| TPU v5p | 459 | 95 | 2.765 | **166** |
| TPU v6e (Trillium) | 918 | 32 | 1.64 | **560** |

!!! warning "这张表该信到什么程度"
    这些是稠密数学的 spec-sheet 峰值。真实 kernel 只能跑到峰值带宽的 **60–80%**、峰值算力的 **40–70%**，而且两个比例都会随 kernel、dtype 和库版本变动。Blackwell 的数字在不同来源里口径尤其不一致（稠密 vs 稀疏、含不含 FP4），所以 B200 那一行请当作数量级而不是规格。真正稳健的是结论的**形状**：ridge point 都聚在几百这个量级，而 decode 的 batch size 都聚在几十这个量级。

有两个读法值得随时能说出来：

- **所有 ridge point 都落在 150–560 这个带里。** 不管手上是哪张卡，「几百 FLOP/byte」就是那道门槛。batch 32 的 decode 在任何一张上都离得很远。
- **L40S 和 TPU v6e 的 ridge point 异常地高**，因为它们把较强的算力配了较弱的带宽。它们在 decode 上的表现比其 FLOP 数字暗示的更差——这正是「对以 decode 为主的机队来说，\$/FLOP 是错误的选型指标」的一个具体例子（[笔记 11](11_cost_modeling.md)）。

### 3.2 把两个阶段放到 roofline 上

```mermaid
flowchart LR
    subgraph RL ["Roofline · H100 · ridge = 295 FLOP/byte"]
        MB["<b>MEMORY-BOUND</b><br>I &lt; 295<br>性能 = I × 3.35 TB/s"]
        CB["<b>COMPUTE-BOUND</b><br>I &gt; 295<br>性能 = 989 TFLOP/s"]
    end
    D1["Decode B=1<br>I ≈ 1<br><b>峰值算力的 0.3%</b>"] --> MB
    D32["Decode B=32<br>I ≈ 32<br><b>峰值算力的 11%</b>"] --> MB
    D256["Decode B=256<br>I ≈ 256<br><b>峰值算力的 87%</b>"] --> MB
    PF["Prefill S=2048<br>I ≈ 2048<br><b>吃满</b>"] --> CB
```

一个 decode step 在理论上最多能达到峰值算力的 $\min(1,\, I/295)$：

| Decode batch | $I$（bf16） | 占 H100 峰值算力的比例 | 被浪费掉的算力 |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0.3% | 99.7% |
| 8 | 8 | 2.7% | 97.3% |
| 32 | 32 | 10.8% | 89.2% |
| 64 | 64 | 21.7% | 78.3% |
| 128 | 128 | 43.4% | 56.6% |
| 256 | 256 | 86.8% | 13.2% |

这张表就是 **batching**（[笔记 2](02_batching.md)）和**投机解码**（[笔记 8](08_speculative_decoding.md)）的全部经济学论证。右边那一列不是需要道歉的低效，而是**可供花掉的库存**。

### 3.3 每个阶段该用哪个利用率指标

一个值得当面说清楚的坑：**MFU 是 decode 的错误指标。**

- **MFU**（Model FLOPs Utilization）= 实际 FLOP/s ÷ 峰值 FLOP/s。对 prefill 和训练有意义。而 batch 32 的 decode step，其 MFU 的*理论上限*就是 11%，所以「我们的 decode MFU 是 9%」描述的是一台调好了的服务器，不是一台坏掉的。
- **MBU**（Model Bandwidth Utilization）=（每步模型必须读的字节数 ÷ 单步耗时）÷ 峰值带宽。这才是 decode 的指标。调好的 decode 循环能到 **60–80% MBU**。低于约 50%，说明时间花在了读权重以外的地方——kernel launch 开销、集合通信、采样、调度间隙——而那是一个**可修复**的诊断（[笔记 4](04_diagnostic_playbook.md)）。

能说出「这里该看 MBU 而不是 MFU，以及这两者为什么会不一样」，是一种很紧凑的方式，用来证明你有的是因果模型而不是名词表。

---

## 第四部分：真实模型上的预算算例

本套笔记全程使用的模型维度：

| | Llama 3 8B | Llama 3 70B |
| :--- | ---: | ---: |
| 参数量 | 8.03 B | 70.6 B |
| 层数 | 32 | 80 |
| 隐藏维度 $d$ | 4,096 | 8,192 |
| Query heads | 32 | 64 |
| **KV heads (GQA)** | **8** | **8** |
| Head dim | 128 | 128 |
| bf16 权重 | **16.1 GB** | **141.2 GB** |
| **每 token 的 KV 字节（bf16）** | **128 KiB** | **320 KiB** |

每 token 的 KV 是 $2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times \text{bytes}$；推导见[笔记 3](03_kv_cache.md)。

### 4.1 单卡 H100 上的 Llama 3 8B：decode step 预算

单步耗时的下界是「总读取字节数 ÷ 带宽」：

$$
T_{\text{step}} \geq \frac{P w + B \cdot S \cdot \text{KV}_{\text{tok}}}{\beta}
$$

取 $B = 32$、$S = 2{,}048$：

| 项 | 字节数 | 3.35 TB/s 下耗时 |
| :--- | ---: | ---: |
| 权重 | 16.1 GB | 4.79 ms |
| KV cache（$32 \times 2048 \times 128$ KiB） | 8.59 GB | 2.56 ms |
| **合计** | **24.7 GB** | **7.36 ms** |

- **ITL 下界：7.4 ms。** 按现实的 70% MBU 算是 **约 10.5 ms**——这也正是你实际会测到的数。
- **吞吐：$32 / 7.36\,\text{ms} = 4{,}350$ tok/s** 理论值，现实约 3,000。
- **实际执行的 FLOPs：$2 \times 8.03\text{e}9 \times 32 = 5.1 \times 10^{11}$**，在 7.36 ms 内完成，即 70 TFLOP/s，**只有峰值的 7%**。这张芯片在满负荷运转的同时，算术上有 93% 在闲着。

对比一下同样 2,048 个 token 的 prefill：$2 \times 8.03\text{e}9 \times 2048 = 3.3 \times 10^{13}$ FLOPs，峰值下 33 ms，现实约 50–70 ms。**Prefill 用大约 7 倍的时间，做了一个 decode step 的 2,048 倍的算术量。**

### 4.2 交叉点：KV 流量什么时候超过权重流量

令两项相等：

$$
B \cdot S \cdot \text{KV}_{\text{tok}} = P \cdot w \quad\Longrightarrow\quad B \cdot S = \frac{P w}{\text{KV}_{\text{tok}}}
$$

| 模型 | $Pw / \text{KV}_{\text{tok}}$ | 2K 上下文的交叉 $B$ | 8K | 32K | 128K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Llama 3 8B | 122,500 token·序列 | 60 | 15 | 3.7 | 0.9 |
| Llama 3 70B | 430,000 token·序列 | 210 | 52 | 13 | 3.3 |

最后一列要仔细读：**对 8B 模型、128K 上下文来说，单单一条序列的 KV cache 每步消耗的带宽就已经超过全部权重之和。** 对这种负载做 batching，吞吐的增长会远低于 §3.2 那张表的暗示，因为你在线性地增加 KV 流量，而权重项固定不动。这就是长上下文服务为什么表现得像一种完全不同的负载的定量原因，也是 [GQA 与 MLA](03_kv_cache.md) 是**带宽收益**而不仅是容量收益的原因。

### 4.3 8×H100（TP=8）上的 Llama 3 70B

张量并行把每卡的权重字节和 KV 字节都除以 8，所以比值不变、绝对耗时下降：

| $B=32$、$S=8192$ 时的项 | 每卡字节数 | 3.35 TB/s 下耗时 |
| :--- | ---: | ---: |
| 权重（141.2 GB / 8） | 17.65 GB | 5.27 ms |
| KV（$32 \times 8192 \times 320$ KiB / 8） | 10.74 GB | 3.21 ms |
| **合计** | **28.4 GB** | **8.48 ms** |

再加上每层的 all-reduce 延迟——[笔记 7](07_parallelism.md) 对这个形状算出约 0.8–1.6 ms。现实 ITL 落在 **14–18 ms**，即每条序列 55–70 tok/s——这和公开测得的 8×H100 上 70B 的数据吻合得足以让人相信这个模型。

**张量并行的论证一句话就够：decode 受带宽约束，而 TP=8 给你买到了 8 倍的聚合带宽。** 它的首要目的不是「装下模型」，更绝对不是为了 FLOPs。

---

## 第五部分：注意力有自己独立的 Roofline

上面全部讨论的是权重矩阵。注意力的行为不同，而这个不同之处正是好几项重要优化所在的位置。

### 5.1 Decode 阶段的注意力在任何 batch 下都是 memory-bound

在一个 decode step 里，对每条序列，注意力要读完该序列的整个 KV cache，并对每个历史 token 做一次点积。bf16 下，每个历史 token、每个 KV head：

- 读取字节：$2 \times d_{\text{head}} \times 2 = 4 d_{\text{head}}$（K 和 V）
- FLOPs：$2 d_{\text{head}}$（$QK^\top$）$+\; 2 d_{\text{head}}$（$PV$）$= 4 d_{\text{head}}$

$$
I_{\text{attn}} = \frac{4 d_{\text{head}}}{4 d_{\text{head}}} = 1 \;\text{FLOP/byte（MHA）}
$$

**强度为 1，而 ridge point 是 295。** 而且关键在于：**batching 完全帮不上忙。** 每条序列有私有的 KV cache，所以 batch 翻倍会让 FLOPs 和字节数同时翻倍。注意力就是 decode 里 batching 救不了的那一部分。

### 5.2 GQA 与 MLA 直接改变这个数字

分组查询注意力让 $G = n_{\text{q heads}} / n_{\text{kv heads}}$ 个 query head 共享一个 KV head。同样的 KV 字节现在喂给了 $G$ 次点积：

$$
I_{\text{attn}} = G \;\text{FLOP/byte}
$$

| 方案 | 例子 | $G$ | $I_{\text{attn}}$ | 70B 形状下每 token KV |
| :--- | :--- | ---: | ---: | ---: |
| MHA | Llama 2 13B | 1 | 1 | 2,560 KiB（按 80 层 64 头计） |
| GQA | Llama 3 70B | 8 | 8 | 320 KiB |
| MQA | Falcon、PaLM | $n_q$（64） | 64 | 40 KiB |
| MLA | DeepSeek-V3 | 有效约 128 | ~100+ | ~69 KiB（61 层，576 维 latent） |

这是解释 MLA 最锋利的角度：**它不只是一个容量技巧。** 通过把 K 和 V 压成一个所有 head 都从中展开的低秩 latent，**它把 decode 注意力的算术强度提高了两个数量级，把注意力从「绝望地 memory-bound」推到了接近 ridge point 的位置。** 这个论断比「它省显存」强得多，而且它才是能证明你理解这个设计为何存在的那一个。

### 5.3 Prefill 的注意力是 $O(S^2)$，最终会占主导

带因果掩码的 prefill 注意力 FLOPs 约为 $2 n_{\text{layers}} S^2 d$。令它等于权重项 $2PS$：

$$
S_{\text{crossover}} \approx \frac{P}{n_{\text{layers}} \cdot d}
$$

| 模型 | $P / (n_L \cdot d)$ | 8K 时注意力占 prefill FLOPs 比例 | 32K | 128K |
| :--- | ---: | ---: | ---: | ---: |
| Llama 3 8B | ~61,000 token | 13% | 54% | 210% |
| Llama 3 70B | ~107,000 token | 8% | 31% | 120% |

在约 8K 上下文以下，注意力在 prefill 里是舍入误差，TTFT 基本随 prompt 长度线性增长；超过约 32K 它就成了主导项，TTFT 转为超线性。**「TTFT 随 prompt 长度是线性还是二次？」这个问题，答案就是把 $S$ 和 $P/(n_L d)$ 作比较**——对一个通常只能得到含糊回答的问题，这是一个干净的、可现推的答案。

---

## 第六部分：为什么 TTFT 和 ITL 的修法互相对立

两个阶段争夺同一张芯片，因此每一个偏袒其中之一的调度决策，都会惩罚另一个。

| 干预 | 对 TTFT 的影响 | 对 ITL 的影响 | 原因 |
| :--- | :--- | :--- | :--- |
| 立刻放行新的 prefill | ↓ 变好 | ↑ **变差** | 该 prefill 占住了这一步，所有正在解码的序列都堵在它后面 |
| 等 decode 排空再做 prefill | ↑ **变差** | ↓ 变好 | decode step 不被打断 |
| 更大的 decode batch | ↑ 变差（等 KV 的队更长） | ↑ 变差 | 每步 KV 流量更多；更多序列争抢 block |
| 更大的 prefill chunk | ↓ 变好 | ↑ 变差 | 单步里塞进了更大一坨计算 |
| 更高的张量并行度 | ↓ 变好 | ↓ 变好 | 两个阶段各自的瓶颈资源都变多了——代价是钱 |
| KV 量化 | ≈ 持平 | ↓ 变好 | 削掉了 decode step 的 KV 项 |

中间那几行正是 **chunked prefill** 存在的理由。它不在「prefill 优先」和「decode 优先」之间二选一，而是把一个长 prefill 切成能与 decode 并肩塞进同一步的小片，把一次 200 ms 的 ITL 尖刺换成二十次 10 ms 的。它是**两台机器之间谈判出来的和解方案**，不是白赚的：因为 prefill 被摊到了更多步上，总 TTFT 会略微上升。[笔记 2](02_batching.md) 会走一遍实现它的调度器代码。

!!! quote "把这段说出来"
    Prefill 和 decode 的算术强度差约两个数量级，因为强度不过就是「每次权重读取携带多少 token」：prefill 让几千个 token 搭同一次权重读取的顺风车，decode 每条序列只带一个 token。H100 的 ridge point 约 295 FLOP/byte，所以 prefill 远在其上、吃满张量核心，而 batch 32 的 decode 强度约 32，只用掉芯片约 11% 的算术能力。这就是为什么 TTFT 是一个计算与排队问题、ITL 是一个带宽问题，为什么它们对相反的调度决策做出反应，以及为什么 decode 闲置掉的那约 89% 算力，恰好就是投机解码要花的预算。

---

## 第七部分：「浪费掉的 FLOPs」台账

把闲置算力显式记账，就把 Tier 2 从一份技术清单变成了一组针对已知预算的交易。在 H100 上 batch 32 时，一个 decode step 会闲置掉约 880 TFLOP/s。

| 技术 | 买到了什么 | 花掉了什么 | 在哪一篇 |
| :--- | :--- | :--- | :--- |
| 更大的 batch | 吞吐，在 KV 流量占主导之前线性增长 | ITL、TTFT、KV 容量 | [笔记 2](02_batching.md) |
| 投机解码 | 小 batch 下的单序列延迟 | 闲置算力；在 batch 大到算力不再闲置之前，别的什么都不花 | [笔记 8](08_speculative_decoding.md) |
| 仅权重 INT4 | 每步的权重字节（4×） | 反量化的额外算力；大 batch 下会反转 | [笔记 5](05_quantization.md) |
| FP8 W8A8 | 权重字节（2×）**和** 算力（2×） | 精度余量；需要 Hopper 及以上 | [笔记 5](05_quantization.md) |
| KV 量化 | KV 字节（2–4×），也就是 batching 摊不薄的那一项 | 长上下文精度 | [笔记 5](05_quantization.md) |
| GQA / MLA | KV 字节**和**注意力强度 | 模型架构——不是服务期可调的旋钮 | [笔记 3](03_kv_cache.md) |
| Chunked prefill | ITL 的稳定性 | 一点点 TTFT | [笔记 2](02_batching.md) |
| 分离式部署 | 两者，且可独立调优 | KV 传输代价、机队复杂度 | [笔记 10](10_disaggregated_serving.md) |

注意其中的模式：**每一项 decode 优化要么是「少搬字节」，要么是「每搬一个字节多干点活」。** decode 那一列里没有任何一项是关于「把算术做得更快」的——因为算术从来就不是约束。能把这个分类说出来，并且能当场把一项没见过的新技术归到其中，才是能推广到你没见过的系统上的那种能力。

---

## 第八部分：这些东西在代码的哪里

路径指 vLLM 的 V1 引擎。发布版本会挪动文件，符号名才是稳定的那部分，所以路径漂移时请 `grep -r "<符号名>"`。

| 关注点 | 文件 | 要找的符号 |
| :--- | :--- | :--- |
| 混合 prefill 与 decode 的统一步 | `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule` |
| 每步 token 预算（chunked prefill 的旋钮） | `vllm/config.py` | `SchedulerConfig.max_num_batched_tokens` |
| batch 构造与 forward | `vllm/v1/worker/gpu_model_runner.py` | `GPUModelRunner.execute_model` |
| 注意力分派，prefill 与 decode 两条路径 | `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionImpl.forward` |
| 阶段区分变成元数据的地方 | `vllm/v1/attention/backends/utils.py` | `CommonAttentionMetadata` |
| TTFT / ITL 测量工具 | `benchmarks/benchmark_serving.py` | `--metric-percentiles`，或 `vllm bench serve` |

这份清单里最值得花二十分钟的，是开着本篇去读 `Scheduler.schedule`，看着同一个 token 预算怎样在等待中的 prefill 和运行中的 decode 之间被切分。第六部分里每一个 trade-off，都是那个函数里的一个分支。

---

## 常见追问

**1. 为什么算术强度公式里没有参数量？更大的模型不是对显存压力更大吗？**
更大的模型搬更多字节，但也**按比例**做更多 FLOPs，所以比值不变——不管 $P$ 多大，$I = 2N/w$。7B 和 700B 在 batch 32 下强度都约为 32，都只用掉 H100 约 11% 的算术能力。$P$ 改变的是**绝对**单步耗时（70B 的 decode step 比 8B 多读约 9 倍字节），因而改变 ITL 和吞吐。强度告诉你**哪种资源在约束你**，$P$ 告诉你**你消耗了多少**。

**2. 既然 decode 是显存带宽受限的，为什么张量并行能加速它？你并没有给单张 GPU 增加带宽。**
你增加的是 GPU 的数量，因而增加的是**聚合**带宽。TP=8 时，每张卡只读 1/8 的权重和 1/8 的 KV head，所以每张卡关键路径上的字节数降到 1/8。代价是每层两次 all-reduce；在 NVLink 上，对 70B 这个形状每步约增加 0.8–1.6 ms，因此扩展是次线性的、最终会停止收益。如果换成以太网而不是 NVLink，集合通信开销会完全占主导——这正是 TP 被限制在单个 NVLink 域内的原因（[笔记 7](07_parallelism.md)）。

**3. FP8 会改变 decode 变成 compute-bound 的那个 batch size 吗？**
对真正的 W8A8（权重**和**激活都是 FP8）来说，**不会**——这一点常常让人意外。FP8 把字节数减半，强度翻倍成 $2N$；但 H100 的 FP8 张量核心峰值算力也翻倍，把 ridge point 从 295 提到约 591。两边同时翻倍，所以交叉点仍然停在每次 forward 约 295 个 token。FP8 买到的是**快 2 倍的 memory-bound 区间**，而不是这个区间终点的位移。仅权重 INT4 则相反：强度变成 $4N$，但 GEMM 在反量化之后仍以 bf16 速率执行，ridge point 不变，于是交叉点降到 $N \approx 74$——这正是 W4A16 在大 batch 下反转、变得比 bf16 **更慢**的原因。

**4. 有人在一个纯 decode 基准上报出 9% 的 MFU，说这是 bug。他说得对吗？**
不对。batch 32 时 decode MFU 的理论上限是 $32/295 = 11\%$，所以 9% 大约是可达上限的 80%——一台健康的服务器。正确的指标是 MBU：每步模型必须读的字节数除以单步耗时，再除以峰值带宽，期望值 60–80%。如果 MBU **也**低，*那时*才有真问题，而原因会是 kernel launch 开销、集合通信、采样或调度间隙，跟模型本身无关。

**5. TTFT 随 prompt 长度是线性还是二次？**
在不同区间里两者都是。Prefill FLOPs 等于 $2PS$（线性，权重）加上约 $2 n_L S^2 d$（二次，注意力）。两项在 $S \approx P/(n_L d)$ 处相等：Llama 3 8B 约 61K token，70B 约 107K。约 8K 以下二次项不到 15%，TTFT 实际上是线性的；约 32K 以上它占主导，TTFT 开始上翘。不过在生产负载下，这两项常常都小于排队等待——所以诊断顺序是「队列 → prefill kernel」，而不是反过来。

**6. 某厂商推出一款算力翻倍、HBM 带宽不变的芯片。你的服务会怎样？**
Prefill 耗时大致减半，TTFT 改善。Decode 在任何现实 batch 下**毫无变化**，因为你本来就没在用手上的算力——ITL 和单序列吞吐的变化约等于零。Ridge point 翻倍，因此变成 compute-bound 所需的 batch size 也翻倍，这反而**拓宽了**投机解码的甜区。这张卡值不值得买，完全取决于你的 prompt/生成长度比；而对聊天形态的流量（99% 墙钟时间在 decode），答案通常是不值得。

**7. 为什么 batch 里一条长上下文请求会拖慢其中所有其他请求？**
Decode step 在整个 batch 上是同步的：每条序列的 token 都在同一次 forward 里产生，而这一步必须等最慢的分量完成才能结束。一条 128K 上下文的序列，会给 8B 模型的一步贡献约 16 GB 的 KV 读取，比 16.1 GB 的权重还多，于是单步耗时大约翻倍——对 batch 里**所有人**都翻倍。这就是为什么 LLM 服务里的延迟隔离本质上是一个显存带宽问题，也是为什么生产调度器要限制单请求上下文长度、或把长请求路由到独立的池子里。

**8. 如果 prefill 是 compute-bound 的，为什么 prefill 期间我的 GPU 利用率只有 45%？**
第一，`nvidia-smi` 的 "GPU utilization" 意思是「有 kernel 驻留」，不是「张量核心在忙」——它在这里几乎没用；请改用 DCGM 的 `SM_ACTIVE`、`TENSOR_ACTIVE` 或 Nsight。第二，prefill 只是**总体上**compute-bound：其中的注意力 kernel 在短上下文下仍可能是 memory-bound 的，而 kernel 之间的空隙（采样、Python 开销、小的 elementwise 算子）是纯延迟。现实的 prefill MFU 是 40–70%；如果低于 30%，去找**过小的 chunk**——`max_num_batched_tokens` 设成 512 时强度是 512，虽然在 ridge point 之上，但 GEMM 形状很差且每步开销占比很高。
