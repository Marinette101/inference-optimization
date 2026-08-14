# 笔记 6：注意力内核——FlashAttention 与在线 Softmax

FlashAttention 常被描述成「一个更快的注意力算法」，而这把机制说反了。它执行的浮点运算次数**和标准注意力完全一样**——反向传播里还更多一些——但它就是更快。加速**完全来自「不把一个巨大的中间矩阵写回 HBM」**，这与本套笔记里贯穿始终的「访存 vs 计算」逻辑是同一套，只是下沉了一层、落到了 kernel 上。

本篇严格推导**在线 softmax**（含数值稳定性论证），用数字走一遍合并过程，算出 **FlashAttention 的 IO 复杂度**，解释 **FlashAttention-2 与 -3** 改了什么、为什么改，覆盖 **decode 阶段的变体**，并把 FlashAttention 与解决完全不同问题的 **PagedAttention** 区分开。

!!! info "溯源信息"
    算法出自 Dao 等人的 *FlashAttention*（NeurIPS 2022）、*FlashAttention-2*（2023）与 *FlashAttention-3*（2024）；在线 softmax 出自 Milakov & Gimelshein（2018）。SRAM 大小与吞吐比值按架构区分，在正文中标注。

---

## 第一部分：问题

### 1.1 标准注意力会实体化一个 $S \times S$ 矩阵

教科书实现，逐 head：

```python
S = Q @ K.T / sqrt(d)      # (N, N)  ← 写入 HBM
P = softmax(S, dim=-1)     # (N, N)  ← 从 HBM 读，再写回 HBM
O = P @ V                  # (N, d)  ← P 又一次从 HBM 读
```

两次 GEMM 是张量核心的活。夹在中间的一切都是对一个 $N \times N$ 矩阵的访存流量。$N = 8192$、fp16 时，这个矩阵**每 head 每层**是 134 MB——而它被写、读、写、再读一遍。

| 开销 | $N = 8192$、$d = 128$、32 heads、单层 |
| :--- | ---: |
| 有效 FLOPs | $4 N^2 d \approx 3.4 \times 10^{11}$ |
| HBM 流量（标准实现） | 约 4 × 134 MB × 32 heads ≈ **17 GB** |
| 算术强度 | $3.4 \times 10^{11} / 1.7 \times 10^{10} \approx 20$ **FLOP/byte** |

**强度 20，对 ridge point 295。** 标准注意力 memory-bound 了 15 倍，而它执行的 FLOPs 并不是它慢的原因。

### 1.2 显存代价同样让人无法接受

除了速度，那个 $O(N^2)$ 的中间量还得**装得下**。$N = 8192$、32 heads 时，**一层**的分数矩阵就是 **4.3 GB** 的激活显存。这就是 2022 年之前长上下文训练和推理不可行的原因——不是因为算术太贵，而是因为中间量放不下。FlashAttention 把注意力的激活显存降到 $O(N)$，而这个改变可以说比加速更有后果。

---

## 第二部分：在线 Softmax

要给注意力分块，就必须在**还没看到整行之前**就对该行算 softmax，因为这一行是一次一个 key block 处理的。而 softmax 看起来禁止这么做：分母是对所有元素求和，用于稳定性的 max 也是对所有元素取最大。在线 softmax 就是让这件事成为可能的技巧。

### 2.1 那个 max 到底为什么在那

数学上朴素的 softmax 是

$$
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

而它在浮点里不可用。fp16 能表示的最大值是 65,504，所以 $x > \ln(65504) \approx 11.09$ 时 $e^{x}$ 就溢出。训练好的模型里注意力 logits 动辄到 20–50，而 fp32 的界限也只是 $x > 88$。**溢出产生 `inf`，`inf/inf` 产生 `NaN`，模型输出就被摧毁了**——不是退化，是摧毁。

安全形式减去逐行最大值：

$$
\text{softmax}(x)_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \qquad m = \max_j x_j
$$

数学上完全等价——$e^{-m}$ 因子上下约掉——但现在每个指数的自变量都 $\leq 0$，所以每个 $e^{x_i - m} \in (0, 1]$。**溢出在结构上变得不可能。** 极负的自变量会下溢，但下溢到零的那一项本来就几乎没有贡献，所以是良性的。这种不对称——溢出是灾难、下溢无害——正是「减最大值」而不是比如「除以某个范数」的全部理由。

代价是安全形式需要**三遍**扫过整行：一遍求 max、一遍求和、一遍归一化。对一个存在 HBM 里的 $N \times N$ 矩阵扫三遍，恰恰是我们想避免的事。

### 2.2 单遍递推

维护一个运行 max $m$ 和一个运行 sum $\ell$，每当 max 移动时就修正 $\ell$。处理第 $t$ 块（局部 max 为 $m^{(t)}$、局部和为 $\ell^{(t)}$）：

$$
m_{\text{new}} = \max(m_{\text{old}},\, m^{(t)})
$$
$$
\ell_{\text{new}} = e^{\,m_{\text{old}} - m_{\text{new}}}\,\ell_{\text{old}} \;+\; e^{\,m^{(t)} - m_{\text{new}}}\,\ell^{(t)}
$$

因子 $e^{m_{\text{old}} - m_{\text{new}}}$ 把此前累积的一切**追溯地**重新以新的最大值为基准。两个修正因子在构造上都 $\leq 1$，所以这个递推**永远不会放大**——稳定性保证在重构之后完好无损。

FlashAttention 的贡献是把同样的重缩放推广到**输出累加器**上，让 $P V$ 乘积也能增量累加：

$$
O_{\text{new}} = e^{\,m_{\text{old}} - m_{\text{new}}}\, O_{\text{old}} \;+\; e^{\,m^{(t)} - m_{\text{new}}}\, P^{(t)} V^{(t)}
$$

对 $\ell$ 的除法推迟到最后一步。**至此注意力变成了一次从不实体化分数矩阵的单遍流式计算**，只需要 $O(B_r \times d)$ 的累加器状态。

### 2.3 走一遍数值合并

取四个 logits $x = [1, 3, 2, 8]$，分成两块。

| | 块 A $= [1, 3]$ | 块 B $= [2, 8]$ |
| :--- | ---: | ---: |
| 局部 max $m$ | 3 | 8 |
| 局部 $\ell$ | $e^{-2} + e^{0} = 1.1353$ | $e^{-6} + e^{0} = 1.00248$ |

合并：

$$
m = \max(3, 8) = 8
$$
$$
\ell = e^{3-8}(1.1353) + e^{8-8}(1.00248) = 0.006738 \times 1.1353 + 1.00248 = 1.010129
$$

直接计算作为校验：$m = 8$，$\ell = e^{-7} + e^{-5} + e^{-6} + e^{0} = 0.000912 + 0.006738 + 0.002479 + 1 = 1.010129$。**完全一致**——在线 softmax **不是**近似。这一点值得明确说出来，因为人们会想当然地以为流式重构必然要牺牲精度，而它没有。

### 2.4 让其余一切成为可能的那个性质

这个合并算子是**可结合的**：把 $(m_1, \ell_1, O_1)$ 与 $(m_2, \ell_2, O_2)$ 合并，任何分组顺序都给出相同结果。于是注意力变成了一次**归约**，而归约可以自由地并行与组合。这一条代数事实在现代服务里被复用了三次：

| 复用 | 切分的是什么 | 为什么重要 |
| :--- | :--- | :--- |
| **FlashAttention** | 单个 query tile 内的 key block | 从不实体化 $S \times S$ |
| **FlashDecoding / split-K** | KV 序列，跨 SM 切分 | query 长度为 1 时恢复并行度（§5） |
| **Cascade / 共享前缀注意力** | 共享前缀 vs 私有后缀 | 每个 batch 读一次共享前缀，而不是每条序列各读一次（[笔记 3 §4.3](03_kv_cache.md)） |

如果本篇除了稳定性论证之外只能记住一件事，就记这个：**在线 softmax 把注意力变成了一次可结合的归约**，之后所有的注意力优化都是对这一点的利用。

---

## 第三部分：分块与 IO 复杂度

### 3.1 循环结构

```mermaid
flowchart TD
    subgraph HBM ["HBM · 慢、大"]
        QK["Q, K, V（各 N × d）"]
        OUT["O（N × d）"]
    end
    subgraph SRAM ["SRAM · H100 每 SM 约 228 KB · 快约 100 倍"]
        QB["Q block（B_r × d）"]
        KB["K,V block（B_c × d）"]
        ACC["累加器：O_i, m_i, ℓ_i"]
    end
    QK -->|"每次外层迭代加载一次"| QB
    QK -->|"每次内层迭代加载"| KB
    QB --> ACC
    KB --> ACC
    ACC -->|"内层循环结束后写一次"| OUT
```

```
对每个 query block i:                    # 外层循环，B_r 行 Q
    把 Q_i 载入 SRAM；初始化 O_i, m_i, ℓ_i
    对每个 key block j:                  # 内层循环，B_c 个 key
        把 K_j, V_j 载入 SRAM
        S_ij = Q_i K_jᵀ / √d            # 留在 SRAM——从不接触 HBM
        m_new = max(m_i, rowmax(S_ij))
        P_ij  = exp(S_ij − m_new)
        O_i   = O_i · exp(m_i − m_new) + P_ij V_j
        ℓ_i   = ℓ_i · exp(m_i − m_new) + rowsum(P_ij)
        m_i   = m_new
    把 O_i / ℓ_i 写回 HBM                # 每个 query block 只写一次
```

块大小的选取要让 $Q_i$、$K_j$、$V_j$ 和累加器装进 SRAM。$B_r = B_c = 128$、$d = 128$、fp16 时约为 $4 \times 128 \times 128 \times 2 = 131$ KB，在 H100 每 SM 228 KB 的共享内存里绰绰有余，在 A100 的 164 KB 里则很紧。**真正决定块大小的是 occupancy**，这就是为什么 FlashAttention 调优出的 tile 尺寸会因架构、因 head 维度而异。

### 3.2 IO 复杂度结论

| | HBM 访问量 |
| :--- | :--- |
| 标准注意力 | $\Theta(N d + N^2)$ |
| FlashAttention | $\Theta(N^2 d^2 M^{-1})$，$M$ 为 SRAM 以元素计的容量 |

比值是 $d^2 / M$。$d = 128$、$M \approx 10^5$ 元素时，即 $16384/10^5 \approx 0.16$——大约是 **HBM 流量降到 1/6**，而且随 SRAM 变大还会更好。注意力 kernel 上实测的墙钟加速是 2–4×，6× 与 2–4× 之间的差距，是因为流量降下来之后 kernel 就不再纯粹受 IO 限制了。

**FLOPs 没变。** 前向执行的正是同样的 $4N^2d$ 次运算；反向执行得**更多**，因为它从保存的 $(m, \ell)$ 统计量**重算**分数和概率，而不是把保存的矩阵读回来。FlashAttention 用额外的算术换更少的访存——在 ridge point 是几百 FLOP/byte 的硬件上这是正确的交易，也是最能证明你理解它是什么的那一句话。

### 3.3 为什么非矩阵乘的 FLOPs 很贵

一个被低估的细节，它解释了 FlashAttention-2 的设计。在 A100 上，张量核心矩阵乘跑 312 TFLOP/s，而非矩阵乘的 FP32 只有 19.5 TFLOP/s——**16 倍的罚金**。每一次 `exp`、每一次重缩放、每一次 rowmax 都按这个速率计费。一个按次数算只有 1% 是非矩阵乘 FLOPs 的 kernel，可能把 14% 的时间花在它们身上。

这就是为什么 FlashAttention-2 的头号改动是**把重缩放移出内层循环**：不再对每个 key block 都缩放 $O_i$，而是先不缩放地累加、最后统一修正一次。纯粹是记账方式的改变，值约 2×。

---

## 第四部分：FlashAttention-2 与 -3

| 版本 | 关键改动 | 达到峰值的比例 |
| :--- | :--- | :--- |
| **FA-1**（2022） | 分块 + 在线 softmax；$O(N)$ 显存 | A100 上约 25–40% |
| **FA-2**（2023） | 减少非矩阵乘 FLOPs；沿序列长度并行（不只是 batch × heads）；改进 warp 划分以削减共享内存流量 | A100 上约 50–70% |
| **FA-3**（2024） | Hopper 专属：TMA 异步拷贝、warp specialization（生产者/消费者）、**让 softmax 与 GEMM 重叠**、FP8 支持 | 约 H100 bf16 峰值的 75%（约 740 TFLOP/s） |

FA-3 的核心想法值得能说出来，因为它与前两代是**性质不同**的优化。**Softmax 和 GEMM 跑在不同的硬件单元上**——指数运算在特殊函数单元上，矩阵乘在张量核心上。在 FA-2 里它们串行：算 $S$、对它做 softmax、再乘 $V$。FA-3 做 warp specialization，让一组 warp 为第 $j$ 块跑 softmax、另一组同时为第 $j+1$ 块跑 GEMM，把 softmax 延迟藏在张量核心工作的背后。这是跨功能单元的指令级流水化，而它之所以可能，正是因为在线 softmax 的形式让各块彼此独立。

FA-2 的并行化改动对**服务**而言尤其重要，比听起来更重要：FA-1 只沿 batch × heads 并行，训练时绰绰有余，但对一台 batch 为 4 的推理服务器来说，是在 132 个 SM 的 H100 上跑 4 × 32 = 128 个 block。加上序列长度并行，恰好修好了「长序列、小 batch」这个情形——而那正是单个长请求的 prefill。

---

## 第五部分：Decode 的问题与 FlashDecoding

上面的一切都在优化「有很多 query 行」的 kernel。**而在 decode 里每条序列恰好只有一行 query**，结构因此变了性质：

| | Prefill 注意力 | Decode 注意力 |
| :--- | :--- | :--- |
| Query 行数 | $N$（数千） | 每条序列 1 行 |
| 工作形状 | $N \times N$ 分数 | $1 \times S$ 分数 |
| 算术强度 | 约 20，memory-bound 但并行度充足 | **约 1（MHA）到约 8（GQA）** |
| 可用并行度 | batch × heads × query block | **只有 batch × heads** |
| 瓶颈 | 分数矩阵的 HBM 流量 | KV cache 的 HBM 流量 |

batch 4、32 heads 时是 128 个并行 block，而 GPU 有 132 个 SM——差不多每个 SM 一个 block，没有余量去掩盖访存延迟。GPU 就在等 KV 读取。

**FlashDecoding** 通过切分 KV 序列本身来修这个问题。每个切片在自己那段 KV cache 上并行算出部分的 $(O, m, \ell)$，再用 §2.2 里**完全相同**的合并规则拼起来——这正是可结合性在兑现价值。batch 4、32 heads、8 个 KV 切分时，并行度升到 1,024 个 block，SM 被填满。

它起作用的区间很明确、值得点名：**小 batch、长上下文。** 大 batch 时 batch × heads 已经填满 GPU，切分只增加归约开销。这就是为什么引擎会按阶段、按形状分派不同的注意力 kernel，而不是只用一个实现，也是为什么「注意力后端的选择」可能是一个真实的性能变量。

---

## 第六部分：FlashAttention 与 PagedAttention

这两个经常被混为一谈。它们解决的是无关的问题，而且是**一起用**的。

| | **FlashAttention** | **PagedAttention** |
| :--- | :--- | :--- |
| 解决的问题 | 分数矩阵的 HBM 流量与 $O(N^2)$ 显存 | 连续预分配 KV 造成的容量浪费 |
| 优化的资源 | 带宽与激活显存 | **容量** |
| 机制 | 分块 + 在线 softmax；分数从不离开 SRAM | Block table 间接寻址；KV 非连续存放 |
| 主要收益 | 注意力 kernel 上 2–4×；$O(N)$ 显存 | 并发序列数约 4× |
| 阶段 | 两者皆有；prefill 收益最大 | Decode（它讲的是 KV **怎么存**） |
| 可组合？ | **可以**——生产 kernel 就是「分页版 FlashAttention」 | 可以 |

一句话区分：**FlashAttention 改变的是注意力「怎么算」；PagedAttention 改变的是 KV cache「怎么存」。** 现代 vLLM 跑的是接受 block table 的 FlashAttention 系列 kernel，两者兼得。能说出「它们是正交的，不是互相竞争的替代品」，是一个小而可靠的信号。

### 这些东西在哪

| 关注点 | 位置 | 符号 |
| :--- | :--- | :--- |
| vLLM 注意力后端 | `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionImpl.forward`、`FlashAttentionMetadata` |
| 后端选择逻辑 | `vllm/attention/selector.py` | `get_attn_backend` |
| 备选后端 | `vllm/v1/attention/backends/flashinfer.py` | `FlashInferImpl` |
| 参考 kernel | `flash-attn` 包 | `flash_attn/flash_attn_interface.py`；CUDA 在 `csrc/` |
| 最易读的实现 | Triton 教程 | `06-fused-attention.py`——真正读懂这个算法最快的地方 |

Triton 的 fused-attention 教程确实是理解它最快的路径：大约 200 行类 Python 代码，在线 softmax 递推就明明白白地写在内层循环里。

!!! quote "把这段说出来"
    FlashAttention 执行的 FLOPs 和标准注意力一样多——反向还更多——而它更快，是因为它从不把 $N \times N$ 的分数矩阵写进 HBM。标准注意力的算术强度约 20，而 ridge point 是 295，所以它 memory-bound 了一个数量级，解法是**少搬字节**而不是**少算数**。使能它的是在线 softmax：维护一个运行 max 和运行 sum，当新的 tile 抬高 max 时，把此前累积的一切乘上 $e^{m_{\text{old}} - m_{\text{new}}}$ 重新基准化。这是**精确**的、不是近似的，而且它保住了让 softmax 可用的那个数值稳定性性质——每个指数自变量都 $\leq 0$，溢出在结构上不可能——这很关键，因为 fp16 在 logit 11 就溢出，而真实注意力 logits 能到 20–50。更深一层的推论是这个合并是**可结合的**，于是注意力变成一次归约——而这正是 FlashDecoding 的 KV 切分和 cascade attention 的共享前缀复用得以成立的原因。

---

## 常见追问

**1. 解释在线 softmax，以及为什么说 FlashAttention 是 IO 思维。**
Softmax 为数值稳定需要逐行 max、为归一化需要逐行 sum，朴素做法要扫三遍。在线 softmax 维护运行 max 和 sum，每当新块抬高 max 就把已累积的和与输出乘上 $e^{m_{\text{old}} - m_{\text{new}}}$——于是变成一次流式单遍且结果精确。这让 FlashAttention 能把计算分块、把分数矩阵留在 SRAM 而不是 HBM。FLOPs 不变，只有访存流量下降，降幅约为 $d^2/M$。之所以说是 IO 思维，是因为出发点就是「注意力的算术强度约 20，而 ridge point 约 295」——它从来就不是受算力限制的。

**2. 为什么是减最大值，而不是别的归一化方式？**
因为失效模式是不对称的。溢出给出 `inf`、再 `inf/inf` 给出 `NaN`，输出被摧毁；下溢给出零，而那一项本来就没有贡献。减最大值保证每个指数自变量 $\leq 0$，让溢出在结构上不可能，同时接受良性的下溢。而余量并不宽裕：fp16 在 logit 约 11.1 处溢出，训练好的注意力 logits 常到 20–50。

**3. FlashAttention 减少 FLOPs 吗？**
不减。前向执行的正是同样的 $4N^2d$ 次运算。反向执行得**更多**，因为它从保存的 $(m, \ell)$ 统计量重算分数和概率，而不是读回一个存好的矩阵。它用额外算术换更少访存，这在 ridge point 是几百 FLOP/byte 的硬件上是正确的交易，也是本套笔记里「富余的 FLOPs 很便宜」这条通则最干净的例子。

**4. FlashAttention-2 为什么需要沿序列长度并行？**
FA-1 只沿 batch × heads 并行。训练时 batch 大，这足以填满 GPU；推理时不行——batch 1、32 heads 在 132 SM 的 H100 上只给出 32 个线程块，75% 的机器闲着。加上序列长度并行，恰好修好了「长序列、小 batch」这个形状，而那正是推理真实的形状。

**5. Decode 时注意力有什么不同，怎么修？**
每条序列只有一行 query 而不是几千行，所以并行度塌缩到 batch × heads，算术强度对 MHA 掉到约 1（GQA-8 约 8）。小 batch 下 GPU 填不满自己。FlashDecoding 把 KV 序列切到多个 SM 上，各自算出部分的 $(O, m, \ell)$，再用同一条在线 softmax 规则合并——而这只有在合并可结合时才成立。它在小 batch、长上下文时有用，在大 batch 时纯属开销，所以引擎会按形状选 kernel。

**6. FlashAttention 和 PagedAttention 是竞品吗？**
不是，它们正交，而且一起用。FlashAttention 改变注意力**怎么算**：分块加在线 softmax，让分数矩阵不进 HBM，买到带宽和 $O(N)$ 激活显存。PagedAttention 改变 KV cache **怎么存**：block table 加非连续分配，买到容量因而买到并发。生产上的 vLLM 跑的是分页版 FlashAttention kernel，两者兼得。

**7. 注意力只占我模型 15% 的 FLOPs，却占 prefill 40% 的时间。为什么？你会做什么？**
因为注意力的算术强度远低于权重 GEMM。GEMM 的强度等于 token 数——几千，compute-bound——而注意力约 20、是 memory-bound 的，所以单位 FLOP 花的时间不成比例地多。先确认真的用上了 FlashAttention 系列 kernel 而不是朴素回退实现，这是常见的配置错误，值好几倍的差距。然后对着架构检查 head 维度和 tile 尺寸，Hopper 上考虑 FA-3。如果上下文长到注意力确实由 $O(S^2)$ 主导，剩下的答案就是架构性的：滑动窗口或稀疏注意力。

**8. 在一款假想的「显存带宽无限」的芯片上，FlashAttention 还值得用吗？**
加速会消失，因为它买到的只有更少的 HBM 流量。但 $O(N)$ 的显存收益还在，而且可以说那才是更重要的一半：标准注意力需要 $O(N^2)$ 的激活显存，8K 上下文、32 heads 时单层就是 4.3 GB，这是一堵与带宽无关的容量墙。所以在那款芯片上你仍然会用它——为了**装得下**，而不是为了**跑得快**。「带宽收益」与「容量收益」之间的这个区分，正是大多数概述略去的部分。
