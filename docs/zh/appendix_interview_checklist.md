# 附录 B：面试就绪自查清单

每一条对应这套笔记要交付的八项能力之一，并附一份**答案骨架**——一个好的口头回答大致的形状，每条约 60–90 秒。骨架是刻意压缩的；如果其中任何一条读起来陌生，那就是指回某篇笔记的路标。

每一条的检验标准都是：*这给了我推理链，还是只给了名词？*

---

## ☐ 1. 用数字解释为什么 prefill 和 decode 受不同资源约束

> 算术强度是「每搬一字节做多少 FLOP」。对 Transformer 的权重矩阵，一次处理 $N$ 个 token 的 forward 做 $2PN$ 次 FLOP、搬 $Pw$ 字节权重，所以强度是 $2N/w$——**参数量被约掉了，bf16 下它就等于 token 数**。Prefill 一次塞进几千个 token；decode 每条序列只有一个，所以强度等于 batch size。H100 是 989 TFLOP/s 对 3.35 TB/s，ridge point 295 FLOP/byte。2,048 token 的 prefill 远在其上、吃满张量核心；batch 32 的 decode 强度是 32，只用掉芯片约 11% 的算术能力。所以 prefill 是 compute-bound 的、决定 TTFT，decode 是 bandwidth-bound 的、决定 ITL——而那约 89% 闲置的 FLOPs，恰好就是投机解码要花的预算。

**预期追问：** 参数量重要吗？（不重要——被约掉了。）FP8 会移动交叉点吗？（W8A8 不会：字节减半但 ridge point 翻倍。）→ [笔记 1](01_prefill_vs_decode.md)

---

## ☐ 2. 算出 KV cache 大小以及由此得到的最大并发

> 每 token 的 KV 是 $2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times$ 字节数——是 **KV** head 数，不是 query head 数，而这正是 GQA 的全部意义。对 Llama 3 70B：$2 \times 80 \times 8 \times 128 \times 2 = 320$ KiB/token。预算是 $0.9 \times \text{HBM} - \text{权重} - \text{预留}$；8×H100 上是 $576 - 141 - 12 \approx 423$ GB。8K 上下文下每条序列要 2.68 GB，所以约 **157 条并发序列**。然后我会核对另外两个天花板——`max_num_seqs`，以及 ITL 触碰 SLO 时的 batch——因为真正的约束是三者中最小的那个，**说出是哪一个在约束**才是真正的答案。

**追问：** 为什么是 KV 不是权重？（权重是固定的；KV 随并发 × 上下文增长。）如果 TP > $n_{\text{kv heads}}$ 呢？（KV head 被复制；每卡 KV 不再缩小。）→ [笔记 3](03_kv_cache.md)

---

## ☐ 3. 解释更大的 batch 对 TTFT、ITL、吞吐各做了什么，以及它们为什么走向不同

> Batching 摊薄的是权重读取：无论 batch 多宽，那 16 GB 每步只读一次，所以吞吐一开始几乎线性上升。但每条序列有私有 KV cache，所以 KV 流量随 batch 增长，ITL 也随之上升。8B 模型、2K 上下文下，从 batch 1 到 128，吞吐乘约 47 而 ITL 只乘约 5。它在交叉点 $BS = Pw/\text{KV}_{\text{tok}}$ 处不再免费——2K 时约 batch 60，8K 时约 15——那里 KV 项超过了权重项。TTFT 又不一样：它在服务器饱和之前是平的，之后吸收全部额外负载而 ITL 大致不变，因为调度器**先服务运行中的请求、再服务等待中的**。

**追问：** 为什么不开到 1024？（先是 KV 容量，然后是 ITL SLO，然后是收益递减。）实践中是什么卡住它？（通常是 KV 预算，不是调度器。）→ [笔记 2](02_batching.md)

---

## ☐ 4. 面对「TTFT 太高」，给出三个候选成因和区分它们的测量

> 我先把延迟拆成排队、prefill、decode 三段，因为有负载时 TTFT 首先是排队指标、其次才是计算指标。三个候选。**饱和**：`num_requests_waiting` 持续为正而吞吐走平——用容量或准入控制修。**KV 颠簸**：`num_preemptions_total` 上升、缓存利用率接近 100%，而且 TTFT 呈断崖而非斜坡——用 FP8 KV、降低 `max_num_seqs` 或加显存修。**prefill 本身的开销**：`request_prefill_time` 压过 `request_queue_time`，且 prompt 偏长——先看 prefix cache 命中率，再看 prompt 是否超过注意力转二次的 $P/(n_L d)$。把它们分开的那一刀是「排队时间 vs prefill 时间」；把前两者分开的计数器是抢占次数。

**追问：** 如果只有部署后最初几个请求慢呢？（冷启动——权重加载与 CUDA graph 捕获。）→ [笔记 4](04_diagnostic_playbook.md)

---

## ☐ 5. 解释量化在 decode 里买到了什么，以及为什么它主要不是关于 FLOPs 的

> Decode 要读完每一个权重才能给每条序列产出一个 token，所以单步耗时是「字节 ÷ 带宽」，而 batch 32 时 FLOPs 只用了约 11%。把权重字节减半几乎能把这一步减半；把 FLOPs 减半则什么都不会变。所以仅权重 INT4 在 batch 1 时给到约 3.8×——但在 batch 128 时只有 1.3×，因为它缩小的是固定的权重项，而随 batch 增长的 KV 项纹丝不动。正确的搭配是权重量化**加上** FP8 KV cache。FP8 W8A8 在性质上不同：Hopper 以 bf16 的 2 倍速率原生执行 FP8，所以它同时把字节减半、把 FLOPs 翻倍，这也是它对 prefill 也有帮助的原因。仅权重 INT4 对 prefill 的作用相反——在 kernel 内被反量化成 fp16——所以在大多数步都含 prefill token 的满载服务器上，它往往是吞吐退化。

**追问：** INT4 什么时候会输？（compute-bound 的步，也就是含 prefill 的步。）为什么 KV 量化更娇气？（误差会累积；key 要过 softmax。）→ [笔记 5](05_quantization.md)

---

## ☐ 6. 解释在线 softmax，以及为什么说 FlashAttention 是 IO 思维

> Softmax 为稳定需要逐行 max、为归一化需要逐行 sum，朴素做法要三遍。在线 softmax 维护运行 max 和 sum，当新 tile 抬高 max 时把已累积的一切乘上 $e^{m_{\text{old}} - m_{\text{new}}}$——一次流式单遍，而且**精确、不是近似**。稳定性论证很关键：fp16 在 $e^{11.1}$ 处溢出，而真实注意力 logits 能到 20–50，所以不减最大值就会得到 `inf` 然后 `NaN`。减掉它让每个指数都 $\leq 0$，溢出在结构上不可能。这就让 FlashAttention 能把计算分块、把 $N \times N$ 的分数矩阵留在 SRAM 而不是 HBM。**FLOPs 不变——反向还更多**——只有流量下降，降幅约 $d^2/M$。之所以说是 IO 思维，是因为注意力的强度约 20，而 ridge point 是 295。而且因为这个合并是**可结合的**，注意力变成一次归约——这正是 FlashDecoding 的 KV 切分和 cascade attention 得以成立的原因。

**追问：** FlashAttention 与 PagedAttention？（正交：一个是**怎么算**，一个是 KV **怎么存**。）→ [笔记 6](06_attention_kernels.md)

---

## ☐ 7. 解释模型什么时候需要多机服务，以及越过那条边界什么会坏掉

> 当「权重 + 一个可用的 KV 预算」超过单机的聚合 HBM 时——8×H100 约 640 GB，所以 bf16 的 405B（约 810 GB）越线，而 141 GB 的 70B 远远没有。坏掉的是张量并行。TP 每层两次 all-reduce，80 层的模型每个 decode step 就是 160 次，每次只携带约 512 KB——所以 decode 的集合通信是**受延迟约束、不是受带宽约束**的，NVLink 上每步约 1 ms。跨机之后延迟从约 5 µs 变成约 25–50 µs，再乘以 160 就占了主导：跨两机的 TP=16 明显比单机 TP=8 更慢。所以要换维度——机内 TP、跨机流水线并行——因为 PP 每个 stage 只做一次点对点交接，而不是 160 次集合通信。代价是 PP 不会把单 token 延迟除掉，它只除显存。而随之而来的编排需求变成「一组 Pod 同生、且在进程启动前就知道 rank」，这正是 LeaderWorkerSet 提供的。

**追问：** 为什么机内不用 PP？（TP 除延迟而 PP 不除，还多个气泡。）→ [笔记 7](07_parallelism.md)

---

## ☐ 8. 解释机密计算的开销落在哪——并为 CPU pinning 的空结果辩护

> CC 只对一条路径征税：host 到 device 的传输，那里在 guest 内存和 GPU 之间夹着 bounce buffer 和 AES-GCM。GPU 内部的计算不受影响，因为 HBM 靠隔离保护而非逐次访问加密——所以所有 roofline 推理仍然成立。稳态 decode 里 host↔device 流量是每步几百字节、约 100 KB/s，而 16 GB 的权重读取和 KV 流量从不离开 HBM。这离那条加密路径有五个数量级。唯一的大传输是加载权重，CC 就显现在那里——数秒到数十秒。所以我那个 CPU pinning 的空结果与这个机制自洽：每请求的主机工作极小，NUMA 局部性够不到关键路径。**但在做出两项我没做的检查之前，我不会宣称因果**：一是确认 pinning 在 CVM 里真的作用到了物理核上（guest 只能绑虚拟 CPU），二是做一个阳性对照，证明在同一批机器上 pinning 能帮到 NUMA 敏感的负载。没有这两项，「无效应」和「旋钮坏了」无法区分。

**追问：** Pinning 在哪会有影响？（CPU KV 卸载、模型加载、共租节点。）CC 真正的代价是什么？（利用率，经由冷启动——不是吞吐。）→ [笔记 9](09_confidential_computing.md)、[笔记 11](11_cost_modeling.md)

---

## 速练题

计时、凭记忆、不看笔记。任何一题超过 90 秒，就回去重读它指向的那篇。

| # | 题目 | 笔记 |
| ---: | :--- | :--- |
| 1 | 算 Llama 3 70B 的每 token KV，再算 8×H100、8K 时的 $B_{\max}$ | [3](03_kv_cache.md) |
| 2 | 算单卡 H100 上 8B、batch 32、2K 上下文的 decode ITL 下界 | [1](01_prefill_vs_decode.md) |
| 3 | 说出 H100 的 ridge point，以及 batch 32 时 decode 用掉多少比例的算力 | [1](01_prefill_vs_decode.md) |
| 4 | 给定 $\alpha = 0.8$、$k = 4$、$c = 0.05$，算投机加速及其上限 | [8](08_speculative_decoding.md) |
| 5 | 说出四种监控特征信号，以及区分每一对的那个计数器 | [4](04_diagnostic_playbook.md) |
| 6 | 用集合通信的算术解释为什么跨机 TP=16 比单机 TP=8 更慢 | [7](07_parallelism.md) |
| 7 | 推导 8×H100 上 70B 的每百万输出 token 成本，bf16 与 FP8 两种 | [11](11_cost_modeling.md) |
| 8 | 解释在线 softmax 的重缩放因子，以及 fp16 为什么逼出了它 | [6](06_attention_kernels.md) |
| 9 | 算聊天流量和摘要流量各自的 P:D 比例 | [10](10_disaggregated_serving.md) |
| 10 | 面对「吞吐走平了」，说出三个成因和区分它们的计数器 | [4](04_diagnostic_playbook.md) |

## 三句不要说的话

| 别说 | 改成 |
| :--- | :--- |
| 「Decode 是 memory-bound 的」*然后就没了* | 「……算术强度等于 batch size，对 ridge point 295，所以 batch 32 时只用了约 11% 的算力」 |
| 「量化让它更快」 | 「量化的是哪个张量、释放的是哪种资源、在哪个 batch 区间——因为仅权重 INT4 在 prefill 为主的步上是退化」 |
| 「GPU 利用率是 100%」 | 「`nvidia-smi` 的利用率不是饱和信号；MBU 是 X%，而 `num_requests_waiting` 是 Y」 |
