# 笔记 4：诊断手册

这是综合篇——面试当天早上要重读的那一篇。笔记 1–3 搭好了因果模型；这一篇把它变成一套流程，用来回答真正会被问到的那个问题：*「这个部署的指标 X 很糟。你会去看什么？」*

下面每一个分支都有相同的三段结构，因为**没有确认测量的诊断只是猜测，没有说明代价的修法只是传闻**：

> **成因 → 确认它的测量 → 修法及其代价**

---

## 第零部分：动手之前，先算三个数

诊断就是「把观测值和预测值做比较」。没有预测就没有比较对象，你只会沦为逐个试旋钮。花九十秒看模型卡就能拿到这三个数：

| # | 数字 | 公式 | 单卡 H100 上的 Llama 3 8B |
| :--- | :--- | :--- | ---: |
| 1 | **权重字节** | $P \times w$ | 16.1 GB |
| 2 | **每 token KV** | $2 n_L n_{\text{kv}} d_h b$ | 128 KiB |
| 3 | **ITL 下界** | $(Pw + B S \text{KV}_{\text{tok}}) / \beta$ | $B{=}32$、$S{=}2048$ 时 7.4 ms |

然后是下面每个分支都会引用的两个导出量：

$$
\text{MBU} = \frac{P w + B \cdot S \cdot \text{KV}_{\text{tok}}}{T_{\text{step}} \cdot \beta}
\qquad
B_{\max} = \frac{u M_{\text{HBM}} - Pw - R}{\text{KV}_{\text{tok}} \cdot S}
$$

**「实测 ITL ÷ 预测 ITL 下界」是服务诊断里信息量最大的一个比值。** 比值在 1.3–1.6（MBU 60–80%）说明访存系统就是约束，剩下的杠杆只能去动字节数。比值等于 3 则说明你的单步时间大部分**不是**花在读权重上，有某个可修复的东西在吃时间。

### 测量清单

| 层次 | 信号 | 来源（vLLM 命名） | 它告诉你什么 |
| :--- | :--- | :--- | :--- |
| **延迟拆分** | queue / prefill / decode 时间 | `vllm:request_queue_time_seconds`、`..._prefill_time_seconds`、`..._decode_time_seconds` | 延迟归谁所有——**永远先看这个** |
| **调度器** | running / waiting 计数 | `vllm:num_requests_running`、`vllm:num_requests_waiting` | 饱和了还是负载不足 |
| **容量** | KV 利用率 | `vllm:gpu_cache_usage_perc` | 离显存天花板有多近 |
| **颠簸** | 抢占次数 | `vllm:num_preemptions_total` | 已经越过天花板——最明确的信号 |
| **每步工作量** | 每次迭代的 token 数 | `vllm:iteration_tokens_total` | token 预算是否起约束 |
| **复用** | prefix cache 命中率 | `vllm:prefix_cache_hits_total / queries_total` | 你避开了多少 prefill |
| **流量形态** | prompt / 生成长度 | `vllm:request_prompt_tokens`、`..._generation_tokens` | 流量到底在压哪个阶段 |
| **硬件** | 显存带宽活跃度 | DCGM `DCGM_FI_PROF_DRAM_ACTIVE` | 真正的 MBU 代理指标 |
| **硬件** | 张量流水线活跃度 | DCGM `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` | 真正的算力利用率 |
| **硬件** | NVLink 字节数 | DCGM `DCGM_FI_PROF_NVLINK_*_BYTES` | TP 带来的集合通信开销 |

!!! danger "会误导你的那个指标"
    `nvidia-smi` 的 "GPU-Util" 报告的是采样区间内**是否有任何 kernel 驻留**。batch 1 和 batch 128 的 decode 循环都会读成约 100%。它无法区分「饱和」与「忙着但空转」，而把它当作利用率信号，是这个领域里最常见的自伤。请改用 `DRAM_ACTIVE` 和 `PIPE_TENSOR_ACTIVE`。

---

## 第一部分：TTFT 太高

```mermaid
flowchart TD
    A["TTFT 太高"] --> B{"queue_time vs<br>prefill_time？"}
    B -->|"queue 占主导"| C{"num_preemptions<br>在上升？"}
    B -->|"prefill 占主导"| D{"prompt 长度<br>分布？"}
    B -->|"都不是——差额无法解释"| E["在客户端测的<br>网络 / tokenizer / 冷启动"]

    C -->|是| C1["<b>KV 颠簸</b><br>修：FP8 KV · ↓max_num_seqs · 更大 HBM"]
    C -->|否| C2{"running &lt;<br>max_num_seqs？"}
    C2 -->|是| C3["<b>受 token 预算约束</b><br>修：↑max_num_batched_tokens"]
    C2 -->|否| C4["<b>真的饱和了</b><br>修：加容量 · 准入控制 · 卸载"]

    D -->|"长 prompt"| D1{"S &gt; P/(n_L·d)？"}
    D1 -->|是| D2["<b>二次注意力</b><br>修：缩短上下文 · 分离 prefill"]
    D1 -->|否| D3{"prefix 命中率？"}
    D3 -->|低| D4["<b>浪费的 prefill</b><br>修：开启/修复 prefix caching · 重排 prompt"]
    D3 -->|高| D5{"chunk &lt; 512 token？"}
    D5 -->|是| D6["<b>掉到 ridge point 以下</b><br>修：↑max_num_batched_tokens"]
    D5 -->|否| D7["<b>已在算力下界</b><br>修：更多 FLOPs · TP · FP8"]
```

| 成因 | 确认测量 | 修法 | 修法的代价 |
| :--- | :--- | :--- | :--- |
| **服务器饱和** | `num_requests_waiting` 持续 > 0；TTFT 在爬而吞吐走平 | 加副本；准入控制；卸载 | 钱，或被拒绝的请求 |
| **KV 颠簸** | `num_preemptions_total` 上升；`gpu_cache_usage_perc` 约 100% | FP8 KV cache（2× 容量）；调低 `max_num_seqs`；换更大的卡 | 长上下文精度；吞吐 |
| **Token 预算太小** | `iteration_tokens_total` 顶在 `max_num_batched_tokens` 上，而 `running < max_num_seqs` | 调高 `--max-num-batched-tokens` | ITL 尖刺回来（笔记 2 §3.1） |
| **长 prompt，二次区间** | prompt 直方图 p95 > $P/(n_L d)$（8B 约 61K） | 缩短上下文；分离 prefill；稀疏/局部注意力 | 质量或机队复杂度 |
| **Prefix cache 没命中** | 明明有共享内容但 `prefix_cache_hits / queries` 很低 | 开启缓存；把共享内容前移；检查 `cache_salt`/LoRA 分叉 | 需要处理跨租户隔离 |
| **Prefill chunk 太小** | `max_num_batched_tokens` < 512 | 提到约 512 以上 | ITL 尖刺 |
| **仅冷启动** | 只有部署后最初几个请求慢 | 预热；启动时捕获 CUDA graph；加快权重加载 | 影响启动而非稳态——见[笔记 9](09_confidential_computing.md) |
| **是在客户端测的** | 服务端 `request_prefill_time` 正常，客户端 TTFT 不正常 | 查网络、LB、tokenizer、流式缓冲 | — |

!!! tip "一句话版本"
    **TTFT 首先是排队指标，其次才是计算指标。** 有负载时 `queue_time` 通常压过 `prefill_time`，所以第一刀永远切在「排队 vs prefill」，而最先看的两个计数器是 `num_requests_waiting` 和 `num_preemptions_total`。

---

## 第二部分：ITL / TPOT 太高

```mermaid
flowchart TD
    A["ITL 太高"] --> B{"实测 ITL ÷<br>预测下界"}
    B -->|"1.0 – 1.6 · MBU 60–80%"| C["<b>已在带宽下界。</b><br>只存在 3 根杠杆"]
    B -->|"&gt; 2 · MBU &lt; 50%"| D{"p99 ≫ p50？"}

    C --> C1["1. 少搬字节<br>FP8 权重 · FP8 KV · 换 GQA/MLA 模型"]
    C --> C2["2. 买更多带宽<br>↑TP · H200/B200"]
    C --> C3["3. 少带序列<br>↓batch——代价是吞吐"]

    D -->|是| D1["<b>队头阻塞</b><br>修：chunked prefill · ↓chunk 大小"]
    D -->|否| E{"num_requests_running？"}
    E -->|"顶在上限"| F{"NVLink 字节高？"}
    E -->|"很低"| E1["<b>不是问题</b><br>小 batch 本来就该低 ITL"]
    F -->|是| F1["<b>集合通信开销</b><br>修：↓TP · 让 TP 留在一个 NVLink 域内"]
    F -->|否| G{"CUDA graph 开了吗？"}
    G -->|"没开 / eager"| G1["<b>Launch 开销</b><br>修：关掉 enforce_eager"]
    G -->|开了| G2["<b>采样 / logits 开销</b><br>修：简化采样 · 检查 guided decoding、logprobs"]
```

| 成因 | 确认测量 | 修法 | 修法的代价 |
| :--- | :--- | :--- | :--- |
| **已在带宽下界** | MBU 60–80%；实测约为预测的 1.3× | FP8 W8A8（约 2×）；FP8 KV（长上下文）；提高 TP；换新卡 | 精度；TP 会推高单 token 成本 |
| **Batch 对 SLO 而言太大** | ITL 严格贴合笔记 2 §2.1 的曲线 | 降低 `max_num_seqs` | 吞吐下降，单 token 成本上升 |
| **队头阻塞** | p99 ITL ≫ p50；尖刺与长 prompt 相关 | 开启/调优 chunked prefill；`long_prefill_token_threshold` | 轻微 TTFT 退化 |
| **集合通信开销** | NVLink 字节高；高 TP 下 ITL ≫ 下界；扩展次线性 | 降低 TP；确保 TP 留在单机内 | 聚合带宽变少；可能装不下 |
| **Kernel launch 开销** | `enforce_eager=True`；小 batch 下 ITL 卡在某个下界；DRAM_ACTIVE 低 | 启用 CUDA graph | 启动时间、graph 占用的显存 |
| **采样开销** | 只有带 logprobs / guided decoding / beam 的请求 ITL 高 | 简化采样；批量编译约束 | 功能损失 |
| **请求内上下文增长** | 随生成推进 ITL 单调上升 | 属预期——用 $B S \text{KV}_{\text{tok}}$ 量化；用 FP8 KV 压平 | 精度 |
| **TP 跨主机** | 集合通信耗时 ≫ 单 NVLink 域的估算 | 跨机用 PP，机内用 TP | 流水线气泡（[笔记 7](07_parallelism.md)） |

---

## 第三部分：吞吐太低

第一个问题根本不是关于服务器的：

```mermaid
flowchart TD
    A["吞吐太低"] --> B{"num_requests_waiting<br>≈ 0 ?"}
    B -->|是| B1["<b>负载不足。</b><br>服务器不是问题所在。<br>先把施加的负载提上去再谈调优"]
    B -->|否| C{"gpu_cache_usage_perc"}
    C -->|"约 100% + 抢占"| C1["<b>受 KV 容量约束</b><br>FP8 KV · 缩短上下文 · 更大 HBM · 换 GQA 模型"]
    C -->|"&lt; 60%"| D{"running == max_num_seqs？"}
    D -->|是| D1["<b>受序列上限约束</b><br>↑max_num_seqs——白捡的收益"]
    D -->|否| E{"iteration_tokens<br>== 预算？"}
    E -->|是| E1["<b>受 token 预算约束</b><br>↑max_num_batched_tokens"]
    E -->|否| F{"DRAM_ACTIVE vs<br>TENSOR_ACTIVE"}
    F -->|"DRAM 高"| F1["<b>受带宽约束</b>——decode 的预期状态<br>量化 · 加卡"]
    F -->|"TENSOR 高"| F2["<b>受算力约束</b>——prefill 为主的流量<br>更多 FLOPs · 做分离"]
```

第一个方框比其余全部加起来还重要。**「我们吞吐低」的报告里有相当大一部分其实是压测客户端的问题**，在提出任何修法之前先问「`num_requests_waiting` 是多少？」，既是正确的工程动作，也是面试里的强信号。这也正是[笔记 2 §5.1](02_batching.md) 描述的那种失效模式。

| 成因 | 确认测量 | 修法 | 修法的代价 |
| :--- | :--- | :--- | :--- |
| **负载不足** | `num_requests_waiting` ≈ 0；步与步之间 GPU 空闲 | 提高客户端并发 | 无——这本来就不是服务器的问题 |
| **受 KV 容量约束** | 缓存利用率约 100%，抢占 > 0 | FP8 KV；缩短 `max_model_len`；更多/更大的卡；换 GQA 或 MLA 模型 | 精度；能力；钱 |
| **受序列上限约束** | `running == max_num_seqs` 而缓存利用率 < 60% | 调高 `--max-num-seqs` | ITL 沿 §2.1 曲线上升 |
| **受 token 预算约束** | `iteration_tokens_total` 顶在预算上 | 调高 `--max-num-batched-tokens` | ITL 尖刺 |
| **受带宽约束** | DRAM_ACTIVE 70–80%，各上限都未起约束 | FP8；加卡；换高带宽型号 | 精度；钱 |
| **受算力约束（prefill 为主）** | TENSOR_ACTIVE 高；prompt ≫ 生成长度 | 更多 FLOPs；把 prefill 分离到算力密集的卡上 | 机队复杂度 |
| **浪费的 prefill** | 有共享前缀的流量上 prefix 命中率低 | Prefix caching | 隔离顾虑 |

---

## 第四部分：单 token 成本太高

$$
\text{每 } 10^6 \text{ token 成本} = \frac{\text{\$/GPU-hr} \times N_{\text{GPU}}}{\text{tokens/hr}} \times 10^6
= \frac{\text{\$/GPU-hr} \times N_{\text{GPU}} \times 10^6}{3600 \times \text{tok/s} \times U}
$$

其中 $U$ 是机队真正在服务的墙钟时间占比。**$U$ 通常是最大的一项，而且几乎从来不是被优化的那一项。** 一台调到完美但利用率 25% 的服务器，单 token 成本是一台平庸但利用率 100% 的四倍。

```mermaid
flowchart TD
    A["单 token 成本太高"] --> B{"机队利用率 U？"}
    B -->|"&lt; 50%"| B1["<b>利用率就是那根杠杆。</b><br>合并 · 自动伸缩 · 多模型复用 · spot/可抢占<br><i>可达 2–4×——比任何 kernel 收益都大</i>"]
    B -->|"&gt; 70%"| C{"TP 度是「装得下」<br>所需的最小值吗？"}
    C -->|否| C1["<b>并行过度</b><br>TP=8 → TP=4 几乎砍半成本<br>前提是 ITL SLO 仍然满足"]
    C -->|是| D{"量化了吗？"}
    D -->|否| D1["<b>FP8 W8A8</b><br>Hopper+ 上约 1.5–2× 吞吐"]
    D -->|是| E{"Prefix 命中率<br>与流量形态匹配吗？"}
    E -->|"低但本可共享"| E1["<b>Prefix caching</b><br>按共享比例削减 prefill 成本"]
    E -->|"已经很好"| F{"所选加速卡的<br>「每 TB/s 单价」？"}
    F --> F1["<b>加速卡选型。</b><br>decode → $/(TB/s) 和 $/GB<br>prefill → $/PFLOP"]
```

| 杠杆 | 典型量级 | 适用场景 | 代价 |
| :--- | ---: | :--- | :--- |
| 提高机队利用率 | **1.5–4×** | 任何忙碌率低于约 60% 的机队 | 调度复杂度、冷启动 |
| 把 TP 降到「刚好装得下」 | 1.5–2× | 为延迟而过度配置的场景 | ITL 上升；必须重新验证 SLO |
| FP8 W8A8 | 1.5–2× | Hopper 及以后 | 少量精度损失；必须做评测 |
| 仅权重 INT4 | **仅小 batch** 下 1–3× | 延迟受限、小 batch 的服务 | 大 batch 下为**负收益**（[笔记 5](05_quantization.md)） |
| FP8 KV cache | 1.2–2× | 长上下文流量 | 长上下文精度 |
| Prefix caching | prefill 上最高 1/(1 − 共享比例) | 共享系统提示、agent、多轮 | 隔离 |
| 选对模型尺寸 | 2–10× | 更小的模型能过质量线时 | 质量；评测工作量 |
| P/D 分离 | 规模化后 1.2–1.5× | 大机队、混合流量 | 复杂度、KV 传输（[笔记 10](10_disaggregated_serving.md)） |
| 按「每带宽单价」换加速卡 | 视情况 | 以 decode 为主的机队 | 迁移成本 |

**排序本身就是洞察。** 利用率和模型选型远远盖过 kernel 级工作，接到「降低服务成本」时第一个问题应该是关于流量和机队形态的，而不是关于引擎的。[笔记 11](11_cost_modeling.md) 会把这套算术从头算到尾。

---

## 第五部分：60 秒分诊

```bash
# 1. 流量到底由什么构成？以 prefill 还是 decode 为主？
curl -s localhost:8000/metrics | grep -E 'request_(prompt|generation)_tokens_sum'

# 2. 延迟在哪？queue vs prefill vs decode。
curl -s localhost:8000/metrics | grep -E 'request_(queue|prefill|decode)_time_seconds_sum'

# 3. 饱和了，还是负载不足？
curl -s localhost:8000/metrics | grep -E 'num_requests_(running|waiting)'

# 4. 顶到显存天花板了吗？在颠簸吗？
curl -s localhost:8000/metrics | grep -E 'gpu_cache_usage_perc|num_preemptions_total'

# 5. Token 预算是那个起约束的上限吗？
curl -s localhost:8000/metrics | grep -E 'iteration_tokens_total'

# 6. Prefill 工作有没有被浪费？
curl -s localhost:8000/metrics | grep -E 'prefix_cache_(queries|hits)_total'

# 7. 真实硬件利用率——不是 nvidia-smi。
dcgmi dmon -e 1002,1004,1005 -c 10     # SM_ACTIVE、PIPE_TENSOR_ACTIVE、DRAM_ACTIVE
```

然后算出那个能解释以上一切的比值：

```
预测 ITL 下界 = (权重字节 + batch × 上下文 × 每token KV) / HBM 带宽
实测 / 预测  →  1.3–1.6 = 健康，memory-bound
                > 2.0    = 有访存之外的东西在吃掉这一步
```

### 四种特征信号，并排对比

大多数真实事故就是这四种之一，而且它们在一屏之内就能区分开：

| 特征 | TTFT | ITL | 吞吐 | `waiting` | `preemptions` | 缓存利用率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **负载不足** | 低 | 低 | 低 | 0 | 0 | 低 |
| **饱和（健康）** | 上升 | 稳定 | **顶在最大值走平** | > 0 | 0 | 高 |
| **KV 颠簸** | **断崖** | 尖刺 | **下降** | > 0 | **上升** | 约 100% |
| **队头阻塞** | 正常 | **p99 ≫ p50** | 正常 | ≈0 | 0 | 中等 |

看一张监控截图、当场说出它属于这四种中的哪一种并给出理由，基本上就是对因果模型的一次完整演示。起区分作用的计数器是 `num_preemptions_total`（把颠簸和健康饱和分开）和 ITL 的 p99/p50 比（把队头阻塞和其余一切分开）。

!!! quote "把这段说出来"
    我会先把延迟拆成排队、prefill 和 decode 三段，因为有负载时 TTFT 通常是排队指标而不是计算指标。如果排队占主导，我看 `num_requests_waiting` 和 `num_preemptions_total`——抢占非零意味着我已经越过 KV 天花板在颠簸，那是容量问题而不是 kernel 问题。如果 prefill 占主导，我去看 prompt 长度相对「注意力转二次」那个点的位置，以及 prefix cache 命中率。对 ITL，我用「每步字节数 ÷ 带宽」算出下界再比较：在下界 1.5 倍以内说明我是 memory-bound 的，剩下的杠杆只有少搬字节、多买带宽、或缩小 batch；远差于下界则说明有访存之外的东西在吃这一步，我会先看 p99 与 p50 的比来判断队头阻塞，再依次查 CUDA graph、集合通信和采样。

---

## 常见追问

**1.「TTFT 太高。」给出三个候选成因，以及区分它们的测量。**
(a) *饱和导致的排队*——`num_requests_waiting` 持续为正而吞吐走平。(b) *KV 颠簸*——`num_preemptions_total` 上升、缓存利用率接近 100%；TTFT 呈断崖而不是斜坡。(c) *prefill 本身的开销*——`request_prefill_time_seconds` 压过 `request_queue_time_seconds`，且 prompt 直方图偏长。把它们分开的那一刀是「排队时间 vs prefill 时间」；把 (a) 和 (b) 分开的计数器是抢占次数。

**2. ITL 是 25 ms，而你预测的下界是 10 ms。走一遍排查。**
2.5 倍的差距说明吃掉这一步的不是访存。先看 p99 与 p50：如果 p99 大得多，说明有长 prefill 落进了 decode step，解法是 chunked prefill。如果分布很紧，先查 CUDA graph（光是 eager 模式就能让小 batch 的 ITL 翻倍），再查 NVLink 计数器看是不是 TP 过高或跨主机带来的集合通信开销，然后查采样——guided decoding 和 logprobs 都会增加每步的主机端工作。如果最后发现 MBU 其实是 70%，那就是我的下界算错了：最可能是我用了**配置的**上下文而不是**实际平均**上下文，这是最常见的算术错误。

**3. 吞吐走平了。怎么区分「受容量约束」「负载不足」和「受带宽约束」？**
按顺序看三个计数器。`num_requests_waiting` ≈ 0 → 负载不足，瓶颈在客户端，服务器上做什么都没用。Waiting > 0 且缓存利用率约 100%、抢占在涨 → 受容量约束，用 FP8 KV、缩短上下文或加显存来修。Waiting > 0、缓存利用率中等、DRAM_ACTIVE 在 70–80% → 受带宽约束，而这正是 decode 的**预期**稳态，剩下能做的只有量化或加卡。

**4. 如果一个服务栈缺一个指标，你会补哪一个？**
按请求拆分的 queue/prefill/decode 延迟。本篇其余一切都从它分叉，没有它你就分不清调度问题和 kernel 问题——这是两种最常见、修法却完全不相交的诊断。如果能补第二个，我会选 `num_preemptions_total`，因为它是 KV 天花板唯一明确的信号，并且能把「吞吐走平了」升级成「吞吐**因为容量**走平了」。

**5. 相同硬件下单 token 成本是竞品的 3 倍。你去哪里找？**
先看利用率——一个忙碌率 25% 的机队，不管服务器调得多好，单 token 成本都是 4 倍，而且这是遥遥领先的最常见答案。然后看并行度：TP=4 就装得下却用了 TP=8，单 token 成本几乎翻倍，只换来不大的 ITL 收益。然后看量化：Hopper 上 FP8 是 1.5–2×，而且常常压根没开。然后看流量形态：如果 prompt 之间有共享前缀而缓存没开，你在为本可跳过的 prefill 付钱。Kernel 级工作放最后，因为它是最小的一项。

**6. 一个部署 p50 延迟极好、p99 极糟。你的第一个假设是什么？**
未切分长 prefill 造成的队头阻塞。单个 8K 的 prefill 会在 10 ms 的基线上给那一步加约 267 ms，这在均值里看不见、在尾部却占主导。通过把 ITL 尖刺与 prompt 长度离群点做相关来确认，然后开启或收紧 chunked prefill。第二个假设是「抢占-重算」，但它产生的是 **TTFT** 尾部而不是 ITL 尾部——所以在二者之间选择前，先确认**是哪个分位**变糟了。

**7. 你怀疑问题在压测客户端而不是服务器。怎么证明？**
证明服务器从未饱和：`num_requests_waiting` 为零、`num_requests_running` 远低于 `max_num_seqs` 和由 KV 推出的 $B_{\max}$ 两者，同时步与步之间 GPU 的 DRAM_ACTIVE 很低。然后做建设性的演示——提高客户端并发，展示吞吐大致线性上升；如果服务器真是约束，它不可能这样上升。这一对观测就是把「我觉得是客户端问题」变成一个结论的东西。

**8. 当 TTFT 和 ITL 互相冲突时，你怎么选择先修哪个？**
按流量的输出长度分布来选，因为它决定了墙钟时间归谁所有。1K prompt、500 token 回答时，decode 占端到端延迟约 99%，所以 ITL 胜出，chunked prefill 是对的。30K prompt、100 token 回答时，prefill 大约占一半，所以 TTFT 胜出，更大的 chunk 是对的。当两者都重要而流量确实是双峰的，答案就不再是一个旋钮，而是**路由**：按流量类别分池——那就是[笔记 10](10_disaggregated_serving.md) 的入口。
