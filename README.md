# inference-optimization

First-principles notes on **LLM inference performance and cost optimization** on GPU and TPU —
TTFT, inter-token latency, throughput, and cost per token.

The organizing claim of these notes is that **prefill and decode are two different machines that
happen to share a chip**, and that almost every serving optimization is a consequence of that one
fact. Everything is argued quantitatively: an order-of-magnitude calculation for every bottleneck
claim, worked examples on concrete models (Llama 3 8B, Llama 3 70B, DeepSeek-V3-class MLA), and a
source path in vLLM or SGLang for every mechanism described.

Published site: <https://marinette101.github.io/inference-optimization/>

Available in English and 简体中文 (use the language switcher in the site header).

## What is here

| Tier | Notes |
| :--- | :--- |
| **Tier 1 — the causal core** | Prefill vs decode · Batching · KV cache · The diagnostic playbook |
| **Tier 2 — differentiators** | Quantization · Attention kernels · Parallelism · Speculative decoding |
| **Tier 3 — from my own data** | Confidential computing overhead · Disaggregated serving · Cost modeling |
| **Practice** | A runnable single-GPU lab that reproduces every curve claimed in Tier 1 |

Companion note repos: [vllm-learning-notes](https://github.com/Marinette101/vllm-learning-notes) ·
[lws-deep-dive](https://github.com/Marinette101/lws-deep-dive) ·
[k8s-deep-dive](https://github.com/Marinette101/k8s-deep-dive) ·
[llm-cc-in-k8s](https://github.com/Marinette101/llm-cc-in-k8s)

## Provenance and honesty policy

| | |
| :--- | :--- |
| Hardware figures | Vendor spec sheets (dense, non-sparse), cited inline. Real kernels reach 60–80% of these |
| Engine internals | vLLM **V1** engine, the v0.9–v0.10 source layout. Symbol names are given alongside paths because paths move |
| Notes written | **2026-08** |

Three rules the notes follow, because getting caught on a number in an interview is worse than
saying "it depends":

1. Every bottleneck claim carries the arithmetic that supports it.
2. Every number that is hardware- or version-dependent is labelled as such, with a range.
3. Where a mechanism is described, the file that implements it is named. If the path has moved,
   grep for the symbol.

## Build locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
mkdocs serve          # http://127.0.0.1:8000
mkdocs build --strict # fail on broken links / nav entries
```

Content lives in `docs/en/` and `docs/zh/` (same filenames per locale). Deployment is
`mkdocs gh-deploy` via `.github/workflows/publish-docs.yml` on every push to `main`.
