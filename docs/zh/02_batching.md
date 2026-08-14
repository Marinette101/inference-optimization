# 笔记 2：批处理——吞吐/延迟曲面

[笔记 1](01_prefill_vs_decode.md) 已经确立：batch 32 时 decode 浪费掉 H100 约 89% 的算术能力。Batching 是花掉这份库存的第一个、也是最便宜的办法：让同一次权重读取服务更多序列。本篇讲这买到了多少、代价是什么，以及为什么现代的答案——**按 token 预算调度，而不是按阶段调度**——让 chunked prefill 白白掉了出来。

本篇覆盖：**static → dynamic → continuous batching 以及各自消除的浪费**、**在真实模型上算出的吞吐/延迟曲面**、**量化队头阻塞**、**chunked prefill**、**逐行读 vLLM V1 调度器循环**，以及**我自己那套三配置基准网格到底在采样什么——包括它没能显示出预期差异的最可能原因**。

!!! info "溯源信息"
    调度器描述依据 vLLM **V1** 引擎 v0.9–v0.10 的布局。`max_num_batched_tokens` 之类的默认值在多个版本间改过好几次；**机制是稳定的，数字不是**。请在你实际运行的版本上执行 `vllm serve --help` 确认。

---

## 第一部分：批处理的三代演进

### 1.1 静态批处理与「参差完成」问题

朴素做法：攒够 $B$ 个请求，一起跑到**所有**请求都吐出 EOS，返回整批，再攒下一批。任何框架的默认行为都是这个，而它浪费 GPU 的程度正比于输出长度的离散程度。

取八个并发聊天请求，输出长度取现实分布：

| 请求 | 输出 token 数 |
| :--- | ---: |
| A | 50 |
| B | 100 |
| C | 150 |
| D | 200 |
| E | 400 |
| F | 600 |
| G | 800 |
| H | 1,000 |
| **有效合计** | **3,300** |

静态批要跑 $\max = 1{,}000$ 步、宽度为 8，也就是 **8,000 个「序列-步」**的容量，只产出 3,300 个 token。**59% 的 batch 槽位在算 padding。** 而且浪费随 $B$ **增长**，因为 $B$ 个样本的最大值会增长而均值不会：若输出长度近似均值 $L$ 的几何分布，$\mathbb{E}[\max] \approx L \ln B$，利用率按 $1/\ln B$ 衰减。静态批处理**规模越大越糟**——这是一个相当反直觉、值得能随口说出的性质。

还有第二种更糟的代价：在批开始后 1 ms 到达的请求，必须等整批跑完。TTFT 继承了**最慢**那个请求的全部生成时间。

### 1.2 连续（in-flight）批处理

解法由 [Orca (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu) 提出、现已普及，叫**迭代级调度**：每次 forward 之前重新组一次 batch。吐出 EOS 的序列立刻离开，它的槽位在**下一步**就从队列里补上，而不是下一批。

```mermaid
flowchart TD
    subgraph SB ["静态批处理 · 8 个槽位"]
        S1["A ▓▓░░░░░░░░ 完成后槽位空转 950 步"]
        S2["H ▓▓▓▓▓▓▓▓▓▓ 1000 步"]
        S3["<b>59% 的槽位-步被浪费</b>"]
    end
    subgraph CB ["连续批处理 · 8 个槽位"]
        C1["A ▓▓ → I ▓▓▓▓ → M ▓▓▓▓"]
        C2["H ▓▓▓▓▓▓▓▓▓▓"]
        C3["<b>EOS 之后一步槽位就被补上</b>"]
    end
    SB -->|"迭代级调度"| CB
```

这个收益**完全是利用率收益**——给定 batch 宽度下的单步耗时并没有变。Orca 报告在固定吞吐下相对 FasterTransformer 有约 36× 的延迟改善；vLLM 又在 Orca 之上报告了 2–4×，主要归因于 PagedAttention 让它能**装下**更多序列（[笔记 3](03_kv_cache.md)）。诚实的总结是：**连续批处理消除浪费，分页 KV 抬高天花板。** 这是解决不同一半问题的两种不同机制。

### 1.3 连续批处理仍然没解决的问题

一旦每步都重组 batch，还剩一个问题：**prefill 和 decode 仍然在争同一步。** 放行一个 8,000 token 的 prefill，意味着这一步要算 8,000 个 token 而不是 $B$ 个，batch 里每条正在解码的序列都得等它。这就是队头阻塞，第三部分会量化它，而 chunked prefill 是它的解法。

---

## 第二部分：算出来的吞吐/延迟曲面

### 2.1 模型

沿用笔记 1，取现实的 70% 显存带宽利用率：

$$
T_{\text{step}}(B, S) = \frac{P w + B \cdot S \cdot \text{KV}_{\text{tok}}}{0.7\,\beta}
\qquad
\text{吞吐} = \frac{B}{T_{\text{step}}}
\qquad
\text{ITL} = T_{\text{step}}
$$

对**单卡 H100 上的 Llama 3 8B**（$Pw = 16.1$ GB，$\text{KV}_{\text{tok}} = 128$ KiB，$0.7\beta = 2.35$ TB/s），固定上下文 $S = 2{,}048$：

| $B$ | 每步 KV 字节 | 每步总字节 | **ITL (ms)** | **吞吐 (tok/s)** | 可行？ |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 0.27 GB | 16.3 GB | **6.96** | **144** | ✓ |
| 2 | 0.54 GB | 16.6 GB | 7.08 | 283 | ✓ |
| 4 | 1.07 GB | 17.1 GB | 7.31 | 547 | ✓ |
| 8 | 2.15 GB | 18.2 GB | 7.77 | 1,030 | ✓ |
| 16 | 4.29 GB | 20.4 GB | 8.68 | 1,843 | ✓ |
| 32 | 8.59 GB | 24.7 GB | **10.51** | **3,044** | ✓ |
| 64 | 17.2 GB | 33.2 GB | 14.17 | 4,516 | ✓ |
| 128 | 34.4 GB | 50.4 GB | 21.50 | 5,953 | ✓ |
| 202 | 54.2 GB | 70.3 GB | 29.96 | 6,720 | **KV 预算耗尽** |
| 256 | 68.7 GB | 84.8 GB | 36.15 | 7,082 | ✗ — 需要 69 GB KV，只有约 54 GB |

从这张表能读出三件事，每一件都是常见面试题的答案：

1. **从 $B=1$ 到 $B=128$，吞吐涨了 47 倍而 ITL 只涨了 5.2 倍。** 这个不对称就是 batching 的全部理由，其成因是原则 2：16.1 GB 的权重项每步只付一次，跟 batch 多宽无关。
2. **曲线是凹的，会走平。** 从 64 翻到 128 只多买到 32% 吞吐；从 128 翻到 256 只多买 19%。一旦 KV 项超过权重项（此处约在 $B \approx 60$，见笔记 1 §4.2），每多一条序列就自带一份字节，batching 不再是白赚的。
3. **天花板是容量，不是曲线。** 在单张 80 GB H100 上，你在 $B \approx 202$ 就用完了 KV block，还没走到平坦段。**你实际能跑多大的 batch，是一个 KV cache 问题，不是调度器问题**——这就是[笔记 3](03_kv_cache.md) 存在的理由。

### 2.2 同一个曲面，按上下文长度切片

固定 $B = 32$，改变 $S$，同样的模型和 GPU：

| 上下文 $S$ | 每序列 KV | 每步 KV 字节 | ITL (ms) | 吞吐 (tok/s) | 最大可行 $B$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 MiB | 2.1 GB | 7.75 | 4,127 | 811（通常 `max_num_seqs` 先起约束） |
| 2,048 | 256 MiB | 8.6 GB | 10.51 | 3,044 | 202 |
| 8,192 | 1 GiB | 34.4 GB | 21.5 | 1,488 | 50 |
| 32,768 | 4 GiB | 137 GB | — | — | **12** |
| 131,072 | 16 GiB | — | — | — | **3** |

在 32K 上下文下，batch 32 **根本装不下**——137 GB 的 KV 对约 54 GB 的预算。**上下文窗口不是延迟旋钮，而是并发旋钮**，而且它按长度比例整倍地移动并发数。上下文翻四倍，可达 batch 除以四，吞吐大约除以四，单 token 成本大约乘以四（[笔记 11](11_cost_modeling.md)）。

### 2.3 这在负载曲线上长什么样

真实的服务基准扫的是**请求速率**而不是 batch size，于是上面的曲面变成了那条熟悉的曲棍球杆：

```mermaid
flowchart LR
    A["低速率<br>B 稳定在很小<br>ITL ≈ 下界<br>TTFT ≈ prefill 耗时"] --> B["拐点<br>B 上升填满容量<br>ITL 开始爬<br>TTFT 仍然低"]
    B --> C["饱和<br>B 顶在 max_num_seqs<br>或 KV 预算上<br>吞吐走平"]
    C --> D["过载<br>队列无界增长<br><b>TTFT → ∞</b><br>ITL 走平，抢占上升"]
```

诊断价值在最后两个方框里：**过了饱和点之后，吞吐不再上升，全部额外负载都被 TTFT 吸收，而 ITL 大致保持平坦。** 所以「TTFT 在爬但 ITL 稳定」不是谜——那是服务器已饱和的特征信号，解法是容量或准入控制，而不是调 kernel。这是[笔记 4](04_diagnostic_playbook.md) 决策树的第一个分支。

---

## 第三部分：量化队头阻塞

### 3.1 一次未切分 prefill 的代价

设服务器稳定地在解码 8B 模型的 32 条序列，ITL 为 10.5 ms。此时来了一个 8,192 token prompt 的请求，它的 prefill 需要

$$
2 \times 8.03\text{e}9 \times 8192 = 1.32 \times 10^{14}\ \text{FLOPs}
$$

在 H100 上按现实的 50% MFU 算，就是**单次 forward 里的 267 ms**。

| | 不切分 | 切成 512 token 的 chunk |
| :--- | :--- | :--- |
| 该 prefill 占用的步数 | 1 | 16 |
| 每个受影响步增加的时间 | +267 ms | +17 ms |
| 另外 32 条序列看到的 ITL | **10.5 ms → 277 ms**（26×） | 10.5 ms → 27 ms（2.6×），持续 16 步 |
| 对 p99 ITL 的影响 | 一个灾难性离群点 | 一个可见但有界的平台 |
| 该到达请求自己的 TTFT | 267 ms | 约 290 ms（**略微变差**——它现在要在 chunk 之间等待） |

这份逐行对比**就是** chunked prefill 的论证，注意最后一行：**TTFT 会略微变差。** Chunked prefill 不是免费的，它用一点均匀的 TTFT 退化，换掉了 ITL 的离群点。如果你的 SLO 是「p99 TTFT 低于 500 ms」而你并不在意 ITL 抖动，那 chunked prefill 就是错误的选择——而这种细微差别，恰恰是「拥有因果模型」与「背诵功能列表」的分界。

### 3.2 为什么在计算量上它几乎免费

把 prefill 切成 chunk，不增加权重矩阵的 FLOPs，只轻微增加注意力 FLOPs：每个 chunk 都要 attend 之前算过的全部位置，总工作量与一次性做完相同，只在 chunk 边界处多读了一点 KV。真实代价是**每个 chunk 是一个更小的 GEMM**。512 token 的 chunk 算术强度是 512——仍在 295 的 ridge point 之上、仍是 compute-bound，但 GEMM 形状更差、每步开销占比更高。低于约 256 token 每 chunk，你就掉到 ridge point 之下，prefill 本身变成 memory-bound——这是一个真实且可避免的退化。

**经验法则：chunk 保持在约 512 token 及以上。** 这就是那个看起来武断的默认值背后的推导。

---

## 第四部分：调度器的代码

### 4.1 vLLM V1 最核心的设计决策

V0 有显式的 prefill 和 decode 阶段，chunked prefill 是一个你去开启的模式。**V1 把这个区分整个删掉了。** 每个请求带着 `num_computed_tokens` 和 `num_tokens`；调度器每次迭代唯一的工作，就是把一份 **token 预算**分配到各个请求上。一次 decode 不过是「还差 1 个 token」的请求；一个 prefill chunk 不过是「还差很多 token」的请求。

这个推论值得明确说出来，因为它既优雅、面试官也喜欢：**在 V1 里 chunked prefill 不是一个特性——它是「按 token 预算调度」这件事的构造性结果。**

### 4.2 那个循环

在 `vllm/v1/core/sched/scheduler.py` 的 `Scheduler.schedule()` 中，形状是这样的：

```python
# 摘自 vllm/v1/core/sched/scheduler.py — Scheduler.schedule() 的意译
token_budget = self.max_num_batched_tokens

# 阶段 A：RUNNING 请求优先认领预算。
while req_index < len(self.running):
    request = self.running[req_index]
    num_new_tokens = min(request.num_tokens - request.num_computed_tokens,
                         token_budget)
    # 尝试为该请求多分配 num_new_tokens 份 KV 槽位。
    while True:
        new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens)
        if new_blocks is not None:
            break
        # KV block 不够了：逐出优先级最低的 running 请求。
        preempted = self.running.pop()          # LIFO：最新到达的先被踢
        self.kv_cache_manager.free(preempted)
        preempted.status = RequestStatus.PREEMPTED
        self.waiting.appendleft(preempted)
    token_budget -= num_new_tokens
    req_index += 1

# 阶段 B：WAITING 请求填满剩余预算。
while self.waiting and token_budget > 0 and len(self.running) < self.max_num_seqs:
    request = self.waiting[0]
    computed_blocks, num_computed = self.kv_cache_manager.get_computed_blocks(request)  # prefix cache
    num_new_tokens = min(request.num_tokens - num_computed, token_budget)
    if self.kv_cache_manager.allocate_slots(request, num_new_tokens) is None:
        break                                   # 没容量了；停止放行
    self.waiting.popleft()
    self.running.append(request)
    token_budget -= num_new_tokens
```

从中要提取五个行为，每一个都可能被问到：

| 行为 | 在哪 | 为什么重要 |
| :--- | :--- | :--- |
| **Running 优先于 waiting** | 阶段 A 在阶段 B 之前 | 在飞的工作永远不会被新到达饿死；这正是 ITL 保持稳定、而 TTFT 成为吸收过载的那个变量的原因 |
| **抢占是 LIFO 的** | `self.running.pop()` | 被逐出的是最新的请求，于是老请求能推进。避免了「大家被同等抢占」的活锁 |
| **抢占走重算路线** | 释放 block，置 `PREEMPTED` | V1 在恢复时丢弃 KV 重新 prefill，而不是换出到主机内存。重算是 compute-bound 的、便宜；把 2.7 GB 走 PCIe 换出去不是 |
| **Prefix cache 命中直接缩小 prefill** | 阶段 B 的 `get_computed_blocks` | 命中的前缀直接减少 `num_new_tokens`，TTFT 按比例下降（[笔记 3](03_kv_cache.md)） |
| **两个互相独立的上限** | `max_num_batched_tokens`、`max_num_seqs` | 前者限制每步工作量（ITL），后者限制并发（显存）。把这两个搞混是常见的调优错误 |

### 4.3 旋钮以及它们真正在做什么

| 参数 | 限制什么 | 调高是为了 | 调低是为了 |
| :--- | :--- | :--- | :--- |
| `--max-num-batched-tokens` | 每步处理的 token 数 | 改善 TTFT 与 prefill 吞吐 | 削减 ITL 尖刺；平滑 p99 |
| `--max-num-seqs` | batch 中驻留的序列数 | 提高吞吐 | 降低 ITL 与 KV 压力 |
| `--gpu-memory-utilization` | 分给权重 + KV 的 HBM 比例 | 抬高并发天花板 | 给激活尖峰 / CUDA graph 留余量 |
| `--max-model-len` | 单请求上下文上限 | 支持更长 prompt | 限制单请求最坏情况的 KV |
| `--enable-prefix-caching` | — | 在公共前缀间共享 KV | （V1 默认已开） |
| `--long-prefill-token-threshold` | 多长算「长 prefill」 | — | 把长 prefill 隔离出延迟关键路径 |

!!! warning "一个作用比大家以为的小得多的旋钮"
    `--max-model-len` **并不**决定 KV cache 池的大小。在 vLLM 里，池大小是 `gpu_memory_utilization × HBM − 权重 − 激活预留`，在启动时算一次，**与 `max_model_len` 无关**。把 `max_model_len` 从 32K 降到 8K 不会释放显存、不会提高并发；它只是拒绝更长的请求并改变一些 profiling 启发式。这一点对于读懂一份基准网格是直接相关的——见第五部分。

---

## 第五部分：用这个曲面重读我自己的基准网格

我那套 Gemini-on-GDC 基准测量了 TTFT、inter-token latency、总响应时间、每分钟请求数和模型加载时间，外加机密 VM 层和 Pod 层的 CPU/内存/GPU 利用率，测试网格是 **CPU pinning 开/关 × 三套在 batch size 和上下文窗口上不同的服务配置**，且**全部在机密计算下运行**。

### 5.1 我当时在采样哪条曲线？

这三套配置是第二部分那个曲面上的三个点——但**具体是哪三个点，完全取决于压测客户端**，而这正是需要说精确的地方。

| 配置轴 | 它在曲面上移动什么 | 只有在……时才可观测 |
| :--- | :--- | :--- |
| **Batch size**（等价于 `max_num_seqs`） | 并发**天花板**，即你能在 §2.1 曲线上向右走多远 | ……施加的负载高到能顶到**原来的**天花板。低于它，这个旋钮是惰性的 |
| **上下文窗口**（等价于 `max_model_len`） | 单请求 KV **上限**；仅在「用它来定池大小」的引擎里，才同时是并发天花板 | ……请求真的用到了更长的上下文。32K 上限下的短 prompt 消耗的是 2K 的 KV，不是 32K |

**一次配置扫描没跑出差异，最可能的原因是：两个旋钮都是天花板，而负载从未顶到天花板。** 如果客户端按固定并发 16 施压，而三套配置把最大 batch 设成 32、64、128，那三次运行**全都跑在 batch 16 上**——同一个点测了三遍。真正重要的是**实际达到的** batch，不是**配置的**那个。

一眼定案的指标是「运行中 batch」这个 gauge——vLLM 里是 `vllm:num_requests_running` 和 `vllm:num_requests_waiting`，或引擎的等价物。如果 `num_requests_waiting` 一直是零，服务器从未饱和，那么任何配置差异都不可能在吞吐上显现。

### 5.2 我本该预期看到什么

在饱和的前提下，第二、三部分预测的形状是：

| 指标 | 相对 batch size 配置的预期形状 | 相对上下文窗口配置的预期形状 |
| :--- | :--- | :--- |
| **ITL** | 平滑上升、略微超线性；大致正比于 $(Pw + B S \text{KV})$ | 随**实际用到的**上下文线性上升，而不是随**配置的**上下文 |
| **TTFT** | 饱和前平坦，之后随排队占主导出现断崖 | 一旦 $S > P/(n_L d)$ 转为二次上升；在此之下为线性 |
| **RPM / 吞吐** | 凹形、趋于饱和；早期收益大，过了 KV/权重交叉点后递减 | 大致按 $1/S$ 下降，因为可达并发就是这样下降的 |
| **总响应时间** | $\text{TTFT} + (N_{\text{out}}-1)\,\text{ITL}$，长输出时由 decode 主导 | 同样的分解 |
| **GPU 利用率（`nvidia-smi`）** | 在**每一种**配置下都接近 100%，**毫无信息量** | 同上 |
| **模型加载时间** | 与以上全部无关 | 无关——但它恰恰是机密计算**确实**会影响的那个指标（[笔记 9](09_confidential_computing.md)） |

GPU 利用率那一行值得单独标出来当教训：`nvidia-smi` 的利用率报告的是「有没有 kernel 驻留」，不是张量核心或访存系统忙不忙。在一台 decode 受限的服务器上，batch 1 和 batch 128 它都读成约 100%。**真正有诊断价值的利用率信号是 MBU**——每步模型必须读的字节数 ÷ 单步耗时 ÷ 峰值带宽——而这需要知道权重字节数和 KV 字节数，也就是**恰好需要笔记 1 里那个模型**。

### 5.3 如果重跑，我会往网格里加什么

1. **扫施加的负载，而不只是扫配置。** 曲面是二维的；在单一负载水平上取三个配置，只采样了穿过它的一条线。
2. **逐步记录实际 batch 与队列深度。** 没有它们，一个空结果是**无法解释**的——你分不清「旋钮没用」和「旋钮从未被触发」。
3. **报 ITL 的 p50/p95/p99，而不是均值。** 队头阻塞（第三部分）几乎全部体现在尾部；均值 ITL 能把每个长 prompt 上 26 倍的离群点藏起来。
4. **记录抢占次数。** 抢占计数上升是 KV 天花板的明确特征信号，它能把「吞吐走平了」升级成「吞吐**因为容量**走平了」。
5. **在各配置间固定 prompt 与输出长度分布。** 否则上下文窗口这一轴会和流量构成混淆，ITL 的差异就无法归因。

!!! quote "把这段说出来"
    Batching 有效，是因为权重读取被摊薄了：8B 模型上从 batch 1 到 128，吞吐涨约 47 倍而 ITL 只涨约 5 倍。它失效于「单序列 KV 流量超过固定的权重流量」之时——2K 上下文约在 batch 60，8K 约在 15——而且在那之前就已经被 KV 容量、而非调度器卡住。连续批处理消除了参差完成的浪费；chunked prefill 消除了连续批处理留下的队头阻塞，把一次 267 ms 的 ITL 尖刺换成十六次 17 ms 的，代价是一点点 TTFT 退化。在 vLLM V1 里，这两者都源自同一个设计决策：**按 token 预算调度，而不是按阶段调度。**

---

## 常见追问

**1. 既然更大的 batch 对吞吐这么好，为什么不把 `max_num_seqs` 设成 1024？**
三个理由，按见效快慢排序。第一，KV 容量：80 GB H100 上 8B 模型在 2K 上下文下约在 batch 202 用完 block，再往上调度器就开始抢占，把吞吐换成了 TTFT 方差。第二，ITL：§2.1 的表显示这个区间里 ITL 从 7 ms 涨到 36 ms，而大多数服务 SLO 都限制 ITL。第三，收益递减：过了 KV/权重交叉点，每条新序列都自带带宽成本，吞吐是凹的，最后一次翻倍买不到 20%。

**2. Chunked prefill 改善 ITL，为什么不无条件打开？它的代价是什么？**
它的代价是一点 TTFT——prefill 现在摊在更多步上，完成得稍晚——以及 chunk 太小时的 GEMM 效率损失。每 chunk 低于约 256 token，你就掉到算术强度的 ridge point 之下，prefill 自身变成 memory-bound。对一个 TTFT SLO 严格、没有 ITL SLO、且以短 prompt 为主的部署，用朴素调度是站得住脚的。在 vLLM V1 里这个机制是无条件的，因为它内生于 token 预算调度；你能调的是**预算**。

**3. 生成到一半 KV cache 用完了会怎样？**
调度器抢占。在 vLLM V1 里，被逐出请求的 block 被释放，恢复时其 token 被重算，按到达时间 LIFO，好让老请求仍能推进。代价是把此前生成的一切重新 prefill 一遍——这就是为什么抢占风暴会同时表现为 TTFT 断崖和吞吐平台。另一条路——把 KV 换出到主机内存——是 V0 的做法，通常更糟：2.7 GB 走 PCIe 按有效约 25 GB/s 算是约 110 ms，而重算那个 prefill 是在 compute-bound 速率下完成的。

**4. 我的吞吐走平了，但 GPU 利用率显示 100%，怎么回事？**
`nvidia-smi` 的利用率意思是「采样窗口内有 kernel 驻留」，而这在任何 batch size 的 decode 循环里都成立。它不是饱和信号。改看三样东西：MBU（60–80% 算健康）、`vllm:num_requests_waiting`（非零说明你受限于调度器处的需求而非 kernel）、`vllm:num_preemptions_total`（非零说明你受限于 KV 容量）。这三者能区分开在 `nvidia-smi` 里长得一模一样的三种平台期。

**5. 为什么 vLLM 宁愿重算被抢占的请求，也不把它的 KV 换出到主机内存？**
因为重算是 compute-bound 的、而 GPU 的算力本来就富余；换出则受 PCIe 带宽约束，而 PCIe 比 HBM 慢 30–100 倍。给 8B 模型重算一个 8K 的 prefill，大约是 130 ms 的、本来就闲着的算力；而把它 1 GiB 的 KV 按现实速率走 PCIe Gen5，**单向**就约 40 ms，还要加上分配抖动，并且会占用 CPU 需要的主机带宽。在机密计算下这个不对称还会更强，因为 host↔device 传输是加密的（[笔记 9](09_confidential_computing.md)）。

**6. 两个部署硬件与模型完全相同，一个 ITL 12 ms、另一个 30 ms。说出三个可能原因。**
(a) 实际 batch size 不同——30 ms 大致是 batch 128 的预测值，12 ms 大致是 batch 16，所以先看 `num_requests_running`。(b) 在飞的上下文长度不同——KV 流量正比于 $B \times S$，同样的 batch 从 2K 换到 8K 会让 KV 项翻四倍。(c) 一个未切分的长 prefill 落进了 batch，把 p99 顶起来而 p50 仍是 12 ms——这也是为什么在这里比较均值是错的统计量。

**7. 提高张量并行度能让我把 batch 开得更大吗？**
能，而且是两重的，这两个原因值得分开说。TP=8 把每卡权重显存除以 8，为 KV block 腾出容量、抬高并发天花板；它同时把每步字节数除以 8，降低 ITL，从而给你腾出可以花在更宽 batch 上的延迟余量。代价是总量上的：用 8 张卡去跑一张卡装得下的东西，除非多出来的吞吐足以补偿，否则单 token 成本会上升——而在「模型已经装不下」这个点之前，它通常补偿不了（[笔记 11](11_cost_modeling.md)）。

**8. 一次针对 `max_num_seqs` 的配置扫描在所有指标上都没有差异。你的第一个假设是什么？**
施加的负载从未顶到**原来的**天花板，因此三套配置跑出的是同一个实际 batch size。`max_num_seqs` 是上界，不是目标。用 `vllm:num_requests_running` 作图来确认——如果它一直远低于三者中最小的配置上限、且 `num_requests_waiting` 为零，那这个旋钮从未被触发，这个空结果对 batching 什么也没说明。第二个假设是：三次运行中真正的约束都是 KV 预算而非 `max_num_seqs`，那样的话提高序列上限在构造上就不可能有帮助。
