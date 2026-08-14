# 笔记 5：量化——每一种到底买到了什么

「量化让模型更快」这句话的真实程度，和「发动机让车动起来」差不多。有用的说法必须点明**量化的是哪个张量**、**因此释放了哪种资源**、以及**收益存在于哪个区间**——因为至少有一种常见的量化形式，会在大多数生产服务器实际所处的那个区间里让服务**变慢**。

组织思想直接来自[笔记 1](01_prefill_vs_decode.md)：decode 受显存带宽约束，所以**对 decode 而言，量化是一项带宽优化，不是 FLOP 优化**。Prefill 受算力约束，所以对 prefill 而言正好相反——而且只有具备原生低精度张量核心支持的格式才对它有帮助。任何量化方案都能在大约十秒内被正确地放进这张网格。

!!! info "溯源信息"
    格式与 kernel 行为按 NVIDIA Hopper（H100/H200）描述；Blackwell 增加了硬件块缩放 FP4，会实质性改变 INT4 的故事，相关论断在出现处会标注。加速倍数的算术使用笔记 1 的模型；实测数字会随 kernel、形状和版本浮动 ±30%。

---

## 第一部分：那张网格

三个张量可以独立量化，它们释放的是不同的资源：

| 量化对象 | 消除的字节 | 帮 prefill？ | 帮 decode？ | 帮容量？ |
| :--- | :--- | :---: | :---: | :---: |
| **仅权重**（W4A16、W8A16） | 每步的权重流量 | ✗（还增加反量化工作） | ✓✓ 小 batch 下 | ✓（权重变小） |
| **权重 + 激活**（W8A8 FP8/INT8） | 权重流量**和** FLOPs | ✓✓ | ✓✓ | ✓ |
| **KV cache**（FP8/INT4 KV） | 每步每序列的 KV 流量 | ✗ | ✓✓ 长上下文下 | ✓✓（2–4× 并发） |

以及「部署缺什么」到方案的映射：

```mermaid
flowchart TD
    Q{"这个部署<br>缺的是什么？"}
    Q -->|"小 batch 下的<br>decode 带宽"| A["<b>仅权重 INT4</b><br>AWQ / GPTQ<br>权重流量最多降到 1/4"]
    Q -->|"decode 带宽<br>与 prefill 算力"| B["<b>FP8 W8A8</b><br>流量 2×，算力 2×<br><i>Hopper+ 上的默认选择</i>"]
    Q -->|"KV 容量或<br>长上下文带宽"| C["<b>FP8 KV cache</b><br>2× 并发<br>KV 流量减半"]
    Q -->|"HBM 容量<br>压根装不下"| D["<b>仅权重 INT4</b><br>70B 塞进 40 GB"]
    B --> E["组合：FP8 W8A8 + FP8 KV<br>同时攻击 decode step 预算<br>的两项"]
    C --> E
```

### 最重要的那一个区分

**仅权重量化并不减少 FLOPs。** 4 bit 权重会在 kernel 内部被反量化成 fp16，矩阵乘法仍以 fp16 速率执行。你买到的是带宽，付出的是一点算力。**FP8 W8A8 两者都减**，因为 Hopper 的张量核心以 bf16 的 2 倍速率原生执行 FP8。这一对句子解释了本篇里全部的性能差异。

---

## 第二部分：算术

### 2.1 纯 decode 的步

单卡 H100 上的 Llama 3 8B，$S = 2048$，KV 保持 bf16（单步耗时 = 字节数 ÷ 3.35 TB/s）：

| $B$ | bf16（16.1 GB） | FP8 W8A8（8.0 GB） | INT4 W4A16（4.0 GB） | INT4 加速 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.87 ms | 2.48 ms | 1.28 ms | **3.8×** |
| 8 | 5.51 ms | 3.11 ms | 1.92 ms | 2.9× |
| 32 | 7.36 ms | 4.96 ms | 3.76 ms | **2.0×** |
| 128 | 15.06 ms | 12.67 ms | 11.47 ms | **1.3×** |
| 202 | 21.0 ms | 18.6 ms | 17.4 ms | 1.2× |

**加速比随 batch 增大而衰减，原因就是 KV cache。** 仅权重量化只缩小固定项；KV 项随 $B$ 线性增长且纹丝不动。到 batch 128 时，KV cache 已占字节数的三分之二，把权重缩小 4 倍只买到 30%。

这立刻指出了正确的组合。再加上 FP8 KV cache：

| $B$ | bf16 权重 + bf16 KV | INT4 权重 + **FP8 KV** | 加速 |
| ---: | ---: | ---: | ---: |
| 32 | 7.36 ms | 2.48 ms | **3.0×** |
| 128 | 15.06 ms | 6.34 ms | **2.4×** |

**在生产 batch 规模下，量化了权重却不量化 KV cache，会把大部分收益留在桌上。** 这是实操上的结论，也是「量化让它更快」这种回答永远到达不了的地方。

### 2.2 仅权重量化会输的那个区间

上面全部假设一步里**只有** decode。而在开着 chunked prefill 的满载服务器上，**大多数步里同时含有 prefill token**，此时每步的 token 数是 **token 预算**——2,048 或 8,192，而不是 decode 的 batch size。那远在 ridge point 之上，所以这一步是 **compute-bound** 的，而在 compute-bound 区间里：

| 格式 | 8B 模型 2,048 token 的每步计算 | 原因 |
| :--- | ---: | :--- |
| bf16 | 峰值 33 ms，50% MFU 下约 66 ms | 基线 fp16 张量核心 GEMM |
| FP8 W8A8 | **峰值 17 ms** | 原生 FP8 张量核心，2× 速率 |
| INT4 W4A16 | **50–83 ms**（比 bf16 差 1.5–2.5×） | kernel 内反量化；没有 INT4 张量核心通路；Marlin 级 kernel 能收窄但填不平 |

所以诚实的总结是（它比一个单一数字有用得多）：

> **仅权重 INT4 是一项面向小 batch、以 decode 为主的服务的延迟优化。在开着 chunked prefill 的满载多租户服务器上，它经常是吞吐上的退化。** FP8 W8A8 在两个区间都赢，是 Hopper 及以后的默认选择。

!!! warning "一个值得在被抓住之前先说清楚的细节"
    教科书里的 roofline 交叉点——bf16 下 decode 在每次 forward 约 295 个 token 时变成 compute-bound，W4A16 是约 74——是**只对权重 GEMM 单独推导**的。一旦把真实 KV 流量算进来，纯 decode 的步在远超这些 batch size 之后仍然是 memory-bound 的，因为 KV 字节随 $B$ 增长而 FLOPs 以同样速率增长。W4A16 真正会输的地方不是「大的 decode batch」，而是**含有 prefill 的步**。把这一点说精确，是比背出交叉点数字强得多的答案。

### 2.3 Blackwell 改写了 INT4 的故事

Hopper 没有 4 bit 张量核心通路，这正是 W4A16 要付算力罚金的全部原因。Blackwell 增加了对块缩放 4 bit 格式（NVFP4/MXFP4）的硬件支持，乘法在低精度下直接执行，而不是先反量化。在那种硬件上，「仅权重量化不减少 FLOPs」这一论断不再成立，4 bit 变成了在两个区间都赢的 W4A4 式收益。**指出「这依赖硬件代际」比给出任何具体加速数字都更有价值**，因为这些格式的公开数据仍在变动。

---

## 第三部分：格式

| 格式 | 位宽 | 范围/结构 | 用在哪 | Hopper 张量核心 |
| :--- | ---: | :--- | :--- | :---: |
| **FP8 E4M3** | 8 | ±448，尾数更细 | 权重、激活、KV | ✓ 原生，2× |
| **FP8 E5M2** | 8 | ±57344，指数更宽 | 梯度；偶尔用于 KV | ✓ 原生 |
| **INT8** | 8 | 均匀，需要好的 scale | 权重 + 激活（SmoothQuant） | ✓ 原生，2× |
| **INT4（分组）** | 4 + scale | 每 64/128 个共享一个 scale | 仅权重（GPTQ/AWQ） | ✗ 反量化成 fp16 |
| **NF4** | 4 | 对正态分布权重信息论最优 | QLoRA 微调 | ✗——服务吞吐很差 |
| **MXFP4 / NVFP4** | 4 + 块 scale | 硬件块缩放 | Blackwell+ | 仅 Blackwell |

**精度真正的落脚点是 scale 的粒度**，而这比位宽更值得拿来讨论：per-tensor 最便宜也最差；per-channel（每个输出通道一个 scale）是常见折中；per-group（沿归约轴每 64–128 个元素一个）才是让 INT4 可用的关键。更细的粒度花掉一点显存和 kernel 复杂度，换回大部分精度。

---

## 第四部分：方法

### 4.1 仅权重：GPTQ 与 AWQ

两者都在解「挑一组 4 bit 权重，使输出误差最小」，区别在怎么解：

| | **GPTQ** | **AWQ** |
| :--- | :--- | :--- |
| 原理 | 逐层二阶误差补偿（基于 Hessian，源自 OBQ） | 激活感知的逐通道缩放：保护激活幅值最大的约 1% 通道 |
| 校准 | 约 128 条序列；逐列求解并更新剩余权重 | 约 128 条序列；搜索逐通道 scale，不更新权重 |
| 生产成本 | 数分钟到数小时 | 数分钟 |
| 典型精度 | 3 bit 下略好；4 bit 下相当 | 4 bit 下相当；对校准集更鲁棒 |
| 服务 kernel | GPTQ-Marlin（快） | AWQ-Marlin（快） |

两者共享、也最值得说出来的那个洞察是：**权重的重要性由「将要与它相乘的激活」决定，而不是由权重自身的幅值决定。** 一个处在大激活通道里的小权重，比一个处在死通道里的大权重更重要。AWQ 把这一点显式化；GPTQ 则通过 Hessian 抵达同一处，而 Hessian 本质上就是伪装过的激活二阶矩。

### 4.2 权重 + 激活：离群值问题与 SmoothQuant

激活不能简单地舍入到 INT8：Transformer 的激活含有系统性的离群通道，比中位数大 10–100 倍，集中在少数几个维度上且跨 token 持续存在。为离群值设定的 per-tensor scale 会摧毁其余一切的分辨率。

**SmoothQuant** 把难度从激活迁移到权重上，而权重能承受，因为它没有离群值：

$$
Y = (X \, \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \, W), \qquad s_j = \frac{\max|X_j|^{\alpha}}{\max|W_j|^{1-\alpha}}
$$

数学上是恒等变换；数值上它压平了激活的动态范围、轻微地拉尖了权重的，$\alpha \approx 0.5$ 在两者间取平衡。FP8 基本绕开了整个问题——浮点格式有指数位，天然能处理宽动态范围——这就是为什么 FP8 W8A8 通常开箱即接近无损，而 INT8 W8A8 需要 SmoothQuant 才能到那个水平。

### 4.3 KV Cache 量化

它直接攻击的正是 batching 摊不薄的那一项：

| KV dtype | 8B 的 KV/token | 8K 时的并发 | Decode 的 KV 流量 | 精度风险 |
| :--- | ---: | ---: | ---: | :--- |
| bf16 | 128 KiB | 50 | 1× | 无 |
| **FP8 E4M3** | 64 KiB | 101 | 0.5× | 小，随上下文增长 |
| INT4 分组 | 约 36 KiB | 约 180 | 约 0.28× | 长上下文下显著 |

有两个性质让 KV 量化的行为与权重量化不同，而且两个都值得不等人问就主动提出来：

1. **误差会沿序列累积。** 在位置 100 写入的量化 key，会在之后**每一个** decode step 被读取。损伤随生成长度复合，而权重量化的误差不会。
2. **Key 比 Value 更敏感。** Key 要过 softmax，而 softmax 会放大分布顶端附近的微小扰动；Value 是被加权平均的，会衰减噪声。非对称方案——给 K 更细的 scale 或更高的精度，给 V 更粗的——正是在利用这一点。

实操推论：**在你的 p99 上下文长度上评估 KV 量化，而不是在 2K 上。** 一个在短对话上无损的方案，在 32K 检索任务上常常有肉眼可见的退化，而 2K 的评测看不见它。

---

## 第五部分：诚实地评估质量

### 5.1 困惑度是必要的，但远远不够

WikiText 上的困惑度是标准汇报指标，而它是一个弱探测器。它在一个由「简单、高概率 token」主导的分布上取平均，所以一个损伤了低概率推理路径的量化几乎不会让它动。MMLU 或 GSM8K 掉好几个点，常常只伴随小数点后第三位的困惑度变化。

### 5.2 评估阶梯

| 层级 | 方法 | 能抓到什么 | 成本 |
| :--- | :--- | :--- | :--- |
| 0 | 困惑度 | 粗暴的损坏——scale 坏了、kernel 有 bug | 分钟 |
| 1 | **在留出 prompt 上与 fp16 logits 做 KL 散度** | 在任何 benchmark 显现之前就抓到分布漂移。**最敏感的廉价信号** | 分钟 |
| 2 | 任务套件：MMLU、GSM8K、HumanEval、IFEval | 推理、代码、指令跟随的退化 | 小时 |
| 3 | **长上下文：在你的 p99 长度上跑 RULER / 大海捞针** | KV 量化的损伤，层级 0–2 完全看不到 | 小时 |
| 4 | 生产 A/B + 偏好打分 | 其余层级做不到的：用户是否察觉得到 | 天 |

层级 1 值得强调，因为它被严重低估而且很便宜。在同一批 prompt 上把完整输出分布与 fp16 参考对比，能在任何聚合分数变动之前很久就检测到变化，而且不需要标注。

### 5.3 一份值得随时备着的回归检查清单

- 在**你实际服务的上下文长度和采样参数**下评估，而不是默认值。
- 在**服务引擎里**测量化后的 checkpoint，而不是在量化库里——kernel 不同，数值也可能不同。
- 包含**长生成**用例；有些故障只在几百个 token 之后才显现。
- 关注**格式遵循与拒答行为**，它们比原始准确率更早退化，而且是用户最先注意到的。
- 追踪**输出长度分布**——一个开始啰嗦的量化模型，不管「对不对」都在烧钱。

---

## 第六部分：实操

```bash
# FP8 W8A8——权重在线量化，权重侧无需校准。
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization fp8

# 预量化 checkpoint（由 llm-compressor 生成），外加 FP8 KV cache。
vllm serve neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8 \
    --kv-cache-dtype fp8

# 面向小 batch、延迟敏感服务的仅权重 INT4。
vllm serve TheBloke/Llama-3-8B-AWQ --quantization awq_marlin

# 确认引擎实际选了什么——它可能悄悄选了另一个 kernel。
curl -s localhost:8000/v1/models | jq
```

| 关注点 | 文件 | 符号 |
| :--- | :--- | :--- |
| 量化方法注册表 | `vllm/model_executor/layers/quantization/__init__.py` | `QUANTIZATION_METHODS` |
| FP8 线性层与 scale | `vllm/model_executor/layers/quantization/fp8.py` | `Fp8LinearMethod` |
| INT4 服务 kernel | `vllm/model_executor/layers/quantization/gptq_marlin.py` | `GPTQMarlinLinearMethod` |
| 由 checkpoint 驱动的方案 | `vllm/model_executor/layers/quantization/compressed_tensors/` | `CompressedTensorsConfig` |
| KV cache dtype 的贯通 | `vllm/config.py` | `CacheConfig.cache_dtype` |
| 生产量化 checkpoint | — | `llm-compressor`（`GPTQModifier`、`SmoothQuantModifier`） |

!!! quote "把这段说出来"
    对 decode 来说，量化是带宽优化而不是 FLOP 优化——decode 要读完全部权重才能给每条序列产出一个 token，所以把权重字节减半几乎能让单步耗时减半，而 FLOPs 本来就不是约束。这就是为什么仅权重 INT4 在 batch 1 时给到约 3.8×，到 batch 128 却只有约 1.3×：它缩小的是固定的权重项，而随 batch 增长的 KV 项纹丝不动——所以正确的搭配是「权重量化 + FP8 KV cache」。FP8 W8A8 在性质上不同，因为 Hopper 原生执行 FP8：它同时把字节减半、把算力翻倍，所以对 prefill 也有帮助。仅权重 INT4 对 prefill 的作用正相反——权重在 kernel 内被反量化成 fp16——所以在大多数步都含 prefill token 的满载服务器上，INT4 往往是吞吐退化而不是收益。

---

## 常见追问

**1. 为什么量化在 decode 上是带宽收益而不是算力收益？**
因为 decode 要读完每一个权重才能给每条序列产出一个 token，所以单步耗时是「字节 ÷ 带宽」，而 batch 32 时的 FLOPs 只有芯片能力的约 11%。把权重字节减半几乎能让单步耗时减半；把 FLOPs 减半则什么也不会变。例外是 Hopper 上的 FP8，其张量核心以 bf16 的 2 倍速率跑 FP8，所以两者都得到——这也是为什么 FP8 能帮到 prefill 而仅权重 INT4 不能。

**2. INT4 什么时候会让服务变慢？**
当这一步是 compute-bound 的时候——在满载服务器上这意味着**任何含 prefill token 的步**，而开着 chunked prefill 时那就是大多数步。4 bit 权重在 kernel 内被反量化成 fp16，GEMM 以 fp16 速率外加反量化开销执行，所以含 prefill 的步比 bf16 慢 1.5–2.5×。因此 INT4 适合小 batch、以 decode 为主、受延迟约束的服务，而对满载的吞吐导向部署常常是错的。在 Blackwell 上，有了硬件块缩放 FP4，这一结论又会反转。

**3. W8A8 选 FP8 还是 INT8？**
Hopper 及以后基本永远选 FP8。两者张量核心吞吐都是 2×，但 FP8 有指数位，能吸收那些逼得 INT8 必须用 SmoothQuant 和精细逐通道校准的 Transformer 激活离群值。FP8 权重量化通常完全不需要校准就接近无损。INT8 在不支持 FP8 的硬件上仍然相关——Ampere 及更早，以及一些加速卡——那里 SmoothQuant 是标准路线。

**4. 我们把权重量化到 INT4，吞吐几乎没动，为什么？**
最可能是 KV cache。batch 128、2K 上下文时，KV 约占每步读取字节的三分之二，所以把权重缩小 4 倍只让总流量降约 30%。把 KV cache 也量化到 FP8，收益就回来了。第二个候选：这些步因为含 prefill token 而是 compute-bound 的，那种情况下 INT4 反而在让你变慢。第三：引擎回退到了慢 kernel——确认选中的是 Marlin 级 kernel 而不是通用反量化通路。

**5. 怎么抓到 benchmark 抓不到的量化回归？**
在留出 prompt 上算量化后与 fp16 输出分布的 KL 散度，它比任何聚合分数早得多地移动，而且不需要标注。然后在**你实际服务的上下文长度**上评估——KV cache 量化随上下文退化，2K 的评测对 32K 的问题是瞎的——再检查格式遵循与拒答行为，它们比原始准确率更早退化、也是用户最先注意到的。最后，在服务引擎里测而不是在量化库里测，因为 kernel 和数值都不同。

**6. 为什么 KV cache 比权重更不好量化？**
两个原因。误差会累积：位置 100 上量化的 key 会在之后每一个 decode step 被读取，损伤随生成长度复合，而权重误差不会。另外 key 要过 softmax，softmax 会放大分布顶端附近的扰动，而 value 是被平均的、会衰减噪声——这就是为什么非对称方案会给 key 比 value 更细的 scale 或更高的精度。

**7. 量化会改变 decode 变成 compute-bound 的那个 batch size 吗？**
对 W8A8 FP8：不会。字节减半，同时因为 FP8 张量核心快 2 倍，ridge point 也翻倍，所以交叉点仍停在每次 forward 约 295 个 token。对仅权重 INT4：ridge point 不变——GEMM 仍以 fp16 速率跑——而强度翻了四倍，所以**权重 GEMM 的**交叉点降到约 74。而实践中 KV 流量会让纯 decode 的步在远超这两个数字之后仍是 memory-bound 的，所以真正重要的交叉点是「这一步含不含 prefill」，而不是 decode 的 batch size。

**8. 为一个服务 70B、流量混合了聊天和长文档的机队，给量化选项排序。**
第一是 FP8 W8A8：接近无损、不需要校准、两个阶段都帮、并且权重显存大致减半——这可能让你从 TP=8 降到 TP=4，而这个成本收益比加速本身还大。第二是 FP8 KV cache，因为长文档流量正是 KV 主导单步、并发被卡住的地方；要专门在长上下文任务上评估它。仅权重 INT4 排最后，而且大概率根本不用：这个机队是吞吐导向且有大量 prefill 的，恰恰是 INT4 会退化的那个区间。
