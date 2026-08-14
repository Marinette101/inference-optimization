# 笔记 12：动手实验手册

读书建立词汇，测量建立直觉。本篇是一套可直接跑的流程，用一张租来的 GPU 复现笔记 1–3 断言的每一条曲线——而且更有用的是，**在每次测量之前先给出一个预测**，好让「不一致」成为信息而不是困惑。

**目标不是产出一套 benchmark。** 目标是用自己的眼睛看到这些形状，并找出这套笔记里那个简单模型**在哪里是错的**——因为在面试里，知道这一点比任何数字都值钱。

下面的结果表都留了 `___` 占位符。边做边填。

---

## 第零部分：准备

### 0.1 选机器

| 方案 | GPU | 模型 | 大致成本 | 理由 |
| :--- | :--- | :--- | ---: | :--- |
| **A（推荐）** | 1× L4 / A10G / RTX 4090，24 GB | Llama 3.2 1B 或 Qwen2.5-1.5B | \$0.4–1.0/hr | 实验 1–4 的现象全都出得来；总花费不到 \$10 |
| B | 1× A100-80 或 H100 | Llama 3.1 8B | \$2–4/hr | 数字与笔记 1–3 的算例完全对应 |
| C | 1× H100 | Llama 3.1 8B **FP8** | \$3–4/hr | 让实验 5 变得有意义 |

方案 A 就够了。曲线在任何尺度下形状都一样——这正是[原则 1](index.md) 的意义。

### 0.2 安装并起服务

```bash
python -m venv venv && source venv/bin/activate
pip install vllm                      # 固定一个版本并记录下来
pip list | grep -E '^(vllm|torch) ' > lab_versions.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > lab_hardware.txt

export MODEL=meta-llama/Llama-3.2-1B-Instruct      # 或你选的模型

vllm serve $MODEL \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --disable-log-requests
```

**记下引擎启动时报告的 KV 预算**——它会打印类似 `GPU KV cache size: ... tokens` 的信息。**那个数字是实验 2 的真值**，而把它和你自己的算术对照，就是第一个检查点。

### 0.3 预测工作表

在**任何**测量之前先跑这个。**先预测**就是整套方法本身。

```python
# predict.py —— 填入你的模型和 GPU，测量之前先跑。
P          = 1.24e9      # 参数量
LAYERS     = 16
KV_HEADS   = 8
HEAD_DIM   = 64
W_BYTES    = 2           # 2 = bf16，1 = fp8
KV_BYTES   = 2           # kv-cache-dtype 的元素大小
HBM_GB     = 24.0
BW_TBS     = 0.300       # TB/s
PEAK_TFLOPS= 121.0       # 稠密 bf16
UTIL       = 0.90        # --gpu-memory-utilization
RESERVE_GB = 1.5         # 激活、CUDA graph、NCCL
MBU        = 0.70        # 现实中能达到的峰值带宽比例

kv_tok  = 2 * LAYERS * KV_HEADS * HEAD_DIM * KV_BYTES
weights = P * W_BYTES
budget  = UTIL * HBM_GB * 1e9 - weights - RESERVE_GB * 1e9

print(f"每 token KV      : {kv_tok/1024:.1f} KiB")
print(f"权重              : {weights/1e9:.2f} GB")
print(f"KV 预算           : {budget/1e9:.2f} GB")
print(f"Ridge point       : {PEAK_TFLOPS*1e12/(BW_TBS*1e12):.0f} FLOP/byte")

for S in (512, 2048, 8192):
    print(f"\n--- 上下文 {S} ---")
    print(f"  B_max（KV 天花板）: {budget/(kv_tok*S):.0f}")
    for B in (1, 8, 32, 64, 128):
        byts = weights + B * S * kv_tok
        if byts > budget + weights:
            print(f"  B={B:4d}  装不下"); continue
        t_mem = byts / (BW_TBS * 1e12 * MBU)
        print(f"  B={B:4d}  ITL 下界 {t_mem*1e3:6.2f} ms   "
              f"吞吐 {B/t_mem:8.0f} tok/s   "
              f"强度 {B:4d} vs ridge {PEAK_TFLOPS*1e12/(BW_TBS*1e12):.0f}")
```

| 测量之前的预测 | 值 |
| :--- | ---: |
| 每 token KV | `___` KiB |
| 权重字节 | `___` GB |
| KV 预算 | `___` GB |
| Ridge point | `___` FLOP/byte |
| 2K 上下文下的 $B_{\max}$ | `___` |
| $B = 32$、2K 时的 ITL 下界 | `___` ms |

---

## 第一部分：实验 1——Batch Size 扫描

**待验证的论断**（[笔记 2 §2.1](02_batching.md)）：随 batch 增长，吞吐上升远快于 ITL，因为权重读取被摊薄而 KV 流量没有。

```bash
MODEL=meta-llama/Llama-3.2-1B-Instruct
mkdir -p results

for C in 1 2 4 8 16 32 64 128 256; do
  vllm bench serve \
    --model $MODEL --base-url http://localhost:8000 \
    --dataset-name random --random-input-len 2048 --random-output-len 128 \
    --max-concurrency $C --num-prompts $((C * 10)) \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --result-filename results/sweep_c${C}.json
  sleep 5
done
```

跑的同时，在第二个终端里抓下**服务端**认为发生了什么——这是大多数人会跳过的部分，而它正是让结果可解释的东西：

```bash
while true; do
  curl -s localhost:8000/metrics \
    | grep -E 'num_requests_(running|waiting)|gpu_cache_usage_perc|num_preemptions_total' \
    | grep -v '^#' | tr '\n' ' '
  echo " @ $(date +%s)"
  sleep 2
done | tee results/server_state.log
```

### 结果

| 并发 | 实际运行 batch | TTFT p50 (ms) | ITL p50 (ms) | **ITL 预测值** | 输出 tok/s | KV 利用率 % | 抢占次数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 2 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 4 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 8 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 16 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 32 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 64 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 128 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |
| 256 | `___` | `___` | `___` | `___` | `___` | `___` | `___` |

### 要检查什么

- [ ] **吞吐上升远快于 ITL。** 笔记预测这个区间内吞吐约 47×、ITL 约 5×。算出你自己的比值：吞吐 `___`× vs ITL `___`×。
- [ ] **吞吐曲线是凹的**，会在 KV 流量超过权重流量之后走平。你预测的交叉点在 $B \cdot S = Pw/\text{KV}_{\text{tok}}$ = `___`。
- [ ] **实测 ITL ÷ 预测下界**保持在一个窄带内。记下来：`___`。若在 1.3–1.6，说明你是 memory-bound 的、模型有效。若它随 batch 上漂，说明有别的东西进入了这一步。
- [ ] **TTFT 先平坦、后陡升。** 那个拐点就是服务器饱和的位置。

!!! tip "最可能出现的意外"
      在并发 1–4 时，实测 ITL 常常**比下界差很多**，因为 kernel launch 开销和 Python 侧的每步成本是固定的、此时无法被摊薄。这是真实现象、值得亲眼一见；它正是[笔记 4](04_diagnostic_playbook.md) 里「小 batch 下 MBU 低于 50%」那个分支的机制。把服务端加上 `--enforce-eager` 再跑一次并发 1，会看到效果**急剧**变差——这就把 CUDA graph 隔离成了原因。

---

## 第二部分：实验 2——找到 KV 天花板

**待验证的论断**（[笔记 3 §2.2](03_kv_cache.md)）：并发被 $\text{预算} / (\text{KV}_{\text{tok}} \times S)$ 卡住，越过它会产生**抢占**，而不是平滑退化。

```bash
# 长上下文、高并发——故意越过天花板。
for C in 16 32 64 128 256; do
  vllm bench serve --model $MODEL --base-url http://localhost:8000 \
    --dataset-name random --random-input-len 8192 --random-output-len 64 \
    --max-concurrency $C --num-prompts $((C * 4)) \
    --percentile-metrics ttft,tpot --metric-percentiles 50,99 \
    --save-result --result-filename results/kv_c${C}.json
  curl -s localhost:8000/metrics | grep -E 'num_preemptions_total' | grep -v '^#'
done
```

### 结果

| 并发 | KV 利用率 % | 抢占（累计） | TTFT p50 | TTFT p99 | 输出 tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | `___` | `___` | `___` | `___` | `___` |
| 32 | `___` | `___` | `___` | `___` | `___` |
| 64 | `___` | `___` | `___` | `___` | `___` |
| 128 | `___` | `___` | `___` | `___` | `___` |
| 256 | `___` | `___` | `___` | `___` | `___` |

| 对照 | 值 |
| :--- | ---: |
| 第零部分算出的 $B_{\max}$ | `___` |
| 首次出现抢占时的并发 | `___` |
| 引擎报告的 KV cache 大小（token）÷ 8192 | `___` |
| **是否吻合在 ±20% 内？** | `___` |

### 要检查什么

- [ ] 天花板以下抢占是**零**，越过之后陡升。这是整个实验里最干净的一个信号。
- [ ] 在天花板处 **TTFT p99 呈断崖**而不是斜坡——就是[笔记 4](04_diagnostic_playbook.md) 四特征表里的那个签名。
- [ ] 越过天花板后**吞吐下降**而不是走平，因为重算把 prefill 算力烧在了已经做过的工作上。
- [ ] 你算的 $B_{\max}$ 与观测到的拐点相差约 20% 以内。如果差很远，通常的元凶是预留项 $R$——去读引擎启动日志里它实际分配的 KV。

---

## 第三部分：实验 3——Chunked Prefill 与队头阻塞

**待验证的论断**（[笔记 2 §3.1](02_batching.md)）：落进 decode batch 的长 prefill 会大幅抬高 ITL p99，而切分把一次大尖刺换成若干次小的。

```bash
# 服务器 A：大 token 预算 → 长 prefill 一步过完。
vllm serve $MODEL --port 8000 --max-num-batched-tokens 16384 --max-model-len 16384

# 服务器 B：小 token 预算 → prefill 被切分。
vllm serve $MODEL --port 8001 --max-num-batched-tokens 512  --max-model-len 16384
```

用**混合**负载去压——稳定的短 decode 加上偶发的长 prompt，这才是让效应显现的关键：

```bash
for PORT in 8000 8001; do
  # 后台：稳定的短 prompt 解码负载
  vllm bench serve --model $MODEL --base-url http://localhost:$PORT \
    --dataset-name random --random-input-len 128 --random-output-len 512 \
    --max-concurrency 16 --num-prompts 160 \
    --percentile-metrics itl,tpot --metric-percentiles 50,95,99 \
    --save-result --result-filename results/hol_short_${PORT}.json &
  sleep 3
  # 前台：向同一台服务器注入偶发的长 prefill
  vllm bench serve --model $MODEL --base-url http://localhost:$PORT \
    --dataset-name random --random-input-len 8192 --random-output-len 16 \
    --max-concurrency 1 --num-prompts 8 --request-rate 0.5 \
    --save-result --result-filename results/hol_long_${PORT}.json
  wait
done
```

### 结果

| | 服务器 A（预算 16384） | 服务器 B（预算 512） |
| :--- | ---: | ---: |
| 短请求 ITL p50 | `___` ms | `___` ms |
| 短请求 **ITL p99** | `___` ms | `___` ms |
| **p99 / p50 比** | `___` | `___` |
| 长请求 TTFT p50 | `___` ms | `___` ms |
| 总体输出 tok/s | `___` | `___` |

### 要检查什么

- [ ] 服务器 A 的 **ITL p99 是其 p50 的很多倍**；服务器 B 的比值接近 1。这就是直接看到的队头阻塞。
- [ ] 服务器 B 的**长请求 TTFT 略差。** 那就是切分的代价，而**看见它**能让你不再把 chunked prefill 描述成白赚的收益。
- [ ] 总吞吐大致不变——切分是在**搬动**延迟，不是在创造它。
- [ ] 再起第三台服务器试 `--max-num-batched-tokens 128`。Prefill 整体应该**变慢**，因为 chunk 掉到了 ridge point 以下（[笔记 2 §3.2](02_batching.md)）。记录：`___`。

---

## 第四部分：实验 4——Prefix Caching

**待验证的论断**（[笔记 3 §4.2](03_kv_cache.md)）：prefix caching 按 prompt 中共享部分的比例降低 TTFT，而对 ITL 毫无作用。

```bash
vllm serve $MODEL --port 8000 --enable-prefix-caching   # （V1 默认开）
vllm serve $MODEL --port 8001 --no-enable-prefix-caching
```

用带长固定前缀的 `sonnet` 数据集，或者自己造一个共享前缀负载：

```bash
python - <<'PY'
import json, random
prefix = "You are a helpful assistant. " * 200      # 约 1000 个共享 token
out = [{"prompt": prefix + f"Question {i}: explain topic {random.randint(0,999)}.",
        "completion": ""} for i in range(200)]
json.dump(out, open("shared_prefix.json", "w"))
PY
```

### 结果

| | Prefix caching 开 | Prefix caching 关 |
| :--- | ---: | ---: |
| TTFT p50，第一遍（冷） | `___` ms | `___` ms |
| TTFT p50，第二遍（热） | `___` ms | `___` ms |
| ITL p50 | `___` ms | `___` ms |
| `prefix_cache_hits / queries` | `___` | 0 |

### 要检查什么

- [ ] **热态 TTFT 按共享比例下降。** 1,050 token 的 prompt 里有 1,000 token 共享前缀时，预期降幅 90%+。你的：`___`%。
- [ ] **ITL 不变。** Prefix caching 只是 prefill 优化——确认这一点比确认 TTFT 收益更有价值，因为这才是人们会搞错的部分。
- [ ] 把共享文本挪到 prompt **末尾**再跑一遍。命中率应该塌到约 0，因为匹配从位置 0 开始。这是整个实验里最有教益的五分钟。

---

## 第五部分：可选实验

### 实验 5——量化（[笔记 5](05_quantization.md)）

```bash
vllm serve $MODEL --port 8000                                   # bf16 基线
vllm serve $MODEL --port 8001 --quantization fp8                # FP8 W8A8（Hopper+）
vllm serve $MODEL --port 8002 --quantization fp8 --kv-cache-dtype fp8
```

| 配置 | B=1 的 ITL | B=32 的 ITL | B=128 的 ITL | 8K 的 $B_{\max}$ | B=128 的 tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| bf16 | `___` | `___` | `___` | `___` | `___` |
| FP8 权重 | `___` | `___` | `___` | `___` | `___` |
| FP8 权重 + FP8 KV | `___` | `___` | `___` | `___` | `___` |

- [ ] **FP8 权重的加速随 batch 增大而缩小**——KV 项没动。由[笔记 5 §2.1](05_quantization.md) 预测；实测：`___`。
- [ ] **加上 FP8 KV 会在大 batch 下把收益找回来**，同时把 $B_{\max}$ 大致翻倍。
- [ ] 做一次快速质量检查——困惑度加上几十条 prompt 与 bf16 输出的对比——亲眼看看困惑度有多不敏感。

### 实验 6——投机解码（[笔记 8](08_speculative_decoding.md)）

```bash
vllm serve $MODEL --port 8001 \
  --speculative-config '{"method":"ngram","num_speculative_tokens":4,
                         "prompt_lookup_max":8,"prompt_lookup_min":3}'
```

刻意在两种负载上测：一个**摘要**类 prompt（输出大量抄输入）和一个**开放式创意**类 prompt。

| 负载 | 接受率 | B=1 的 ITL | B=32 的 ITL | B=128 的 ITL |
| :--- | ---: | ---: | ---: | ---: |
| 摘要，关投机 | — | `___` | `___` | `___` |
| 摘要，开投机 | `___` | `___` | `___` | `___` |
| 创意，开投机 | `___` | `___` | `___` | `___` |

- [ ] 两种负载的接受率差异**极大**——这就是本实验的要点，也是 $\alpha$ 必须在生产而不是基准里测的理由。
- [ ] 加速随 batch 增大而缩小，而且侵蚀比纯模型预测的更快，因为草稿自身的代价也在涨。
- [ ] 检查 $(1 - \alpha^{k+1})/(1-\alpha)$ 是否预测得中你观测到的「每次 verify 的 token 数」：`___`。

---

## 第六部分：作图与写入笔记

```python
# plot.py —— 值得拥有的三张图。
import json, glob, matplotlib.pyplot as plt

rows = []
for f in sorted(glob.glob("results/sweep_c*.json")):
    d = json.load(open(f))
    rows.append((d["max_concurrency"], d["median_itl_ms"],
                 d["output_throughput"], d["median_ttft_ms"]))
rows.sort()
c, itl, tput, ttft = zip(*rows)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(c, itl, "o-");  ax[0].set(xscale="log", xlabel="并发", ylabel="ITL p50 (ms)",
                                     title="ITL vs batch —— 应缓慢上升")
ax[1].plot(c, tput, "o-"); ax[1].set(xscale="log", xlabel="并发", ylabel="输出 tok/s",
                                     title="吞吐 vs batch —— 凹形、趋于饱和")
ax[2].plot(c, ttft, "o-"); ax[2].set(xscale="log", xlabel="并发", ylabel="TTFT p50 (ms)",
                                     title="TTFT vs batch —— 平坦，然后拐点")
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/curves.png", dpi=150)
```

把 `predict.py` 给出的**预测** ITL 下界叠到第一张图上。两条线之间的间距**就是**你的 MBU，而把这个间距随 batch 变化画出来，比任何单个数字都更有信息量。

### 当测量与预测不一致时

真正的学习发生在这里。按下表往下排查：

| 症状 | 最可能的原因 | 怎么查 |
| :--- | :--- | :--- |
| **小** batch 下 ITL 远差于下界 | Kernel launch / 每步开销没被摊薄 | 与 `--enforce-eager` 对比；差距应该拉大 |
| **所有** batch 下 ITL 都远差于下界 | 带宽假设错了，或注意力后端选错了 | `nvidia-smi -q -d CLOCK` 看降频；查启动日志里选中的后端 |
| ITL **好于**下界 | 你的上下文比假设的短——在飞的实际 KV 更少 | 用 `request_prompt_tokens` 的均值，而不是配置的长度 |
| $B_{\max}$ 远低于预测 | 预留项 $R$ 比假设的大 | 读引擎启动时报告的 KV cache 大小 |
| 吞吐在各并发下都持平 | 压测客户端是瓶颈 | `num_requests_waiting` ≈ 0 → [笔记 2 §5.1](02_batching.md) |
| 一切都有 ±20% 噪声 | 热降频、共租、或 prompt 太少 | 调高 `--num-prompts`；查时钟；重复多轮 |

**把这些不一致写进笔记。** 一篇写着「模型预测 7.4 ms、我测到 11.2 ms，原因如下」的笔记，在面试里比一篇只有预测值的笔记值钱得多。

---

## 常见追问

**1. 为什么扫并发而不是扫 `max_num_seqs`？**
因为 `max_num_seqs` 是上界不是目标——实际 batch 是施加负载产生的、再被这个上界和 KV 预算截住。在负载固定的前提下扫这个上界，常常产出三个一模一样的测量，而那正是[笔记 2 §5.1](02_batching.md) 描述的失效模式。**扫负载**，并记录实际 batch，这样你才知道自己采样的是曲面上的哪个点。

**2. 为什么要在客户端数字之外记录 `num_requests_running`？**
因为它是唯一能确定「这次运行对应吞吐/延迟曲面上哪个点」的方式。客户端并发是**施加的**负载；服务端运行中的 batch 才是真正决定单步耗时的东西。没有它，一个平坦的结果是无法解释的——你分不清「旋钮没用」和「旋钮从未被触发」。

**3. 我测到的 ITL 是预测下界的 1.5 倍，模型错了吗？**
没错——那正是 65–70% 的预期 MBU。下界假设 100% 的峰值带宽，而没有任何真实 kernel 能做到。比值在 1.3–1.6 就确认了你是 memory-bound 的、模型在起作用。该担心的是比值超过 2，或者比值**随 batch 变化**——两者都说明有权重和 KV 读取之外的东西在吃这一步。

**4. 哪一个实验最能证明 decode 是 memory-bound 的？**
实验 1 的吞吐那一列。从 batch 1 到 128，吞吐乘了大约 40–50 倍而 ITL 只乘了约 5 倍。如果 decode 是 compute-bound 的，吞吐会是平的——每个 token 无论多少序列共享这一步都要花同样的算术。这个不对称之所以可能，唯一的原因就是主导成本是一次被整个 batch 共享的权重读取。

**5. 为什么把共享文本挪到末尾之后 prefix caching 就失效了？**
因为匹配是从位置 0 开始的哈希链：一个 block 的身份取决于它之前的每一个 token，所以前面接着不同内容的共享**后缀**会哈希成不同的值，无法复用。这是整个实验里最可行动的一条——把系统提示和 few-shot 例子放前面、把每用户内容放后面，是很多部署白白送掉的免费 TTFT。

**6. 这个实验该花多少钱？**
方案 A 下不到 \$10。实验 1–4 含准备大约两小时 GPU 时间，可选实验再加一小时。刻意保持便宜：目标是用自己的眼睛看到四五种曲线形状，而不是产出可发表的 benchmark，而在「理解第三位有效数字为什么在那里」面前，第五位有效数字的边际价值是零。
