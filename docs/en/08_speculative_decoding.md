# Note 8: Speculative Decoding

Speculative decoding is the clearest payoff of [Note 1](01_prefill_vs_decode.md). Decode leaves
~89% of an H100's arithmetic idle at batch 32; speculative decoding spends that inventory on
*guessing ahead*, and verifies the guesses at almost no marginal cost because **verifying $k+1$
tokens for a sequence requires the same weight read as verifying one.**

It is the technique that most rewards a first-principles explanation, because "a small model
guesses and a big model checks" describes the mechanism but not the reason it works. The reason is
the roofline.

This note covers **the algorithm and why it is exactly lossless**, **acceptance-rate arithmetic**,
**the speedup model with worked numbers**, **where the win actually erodes — which is not where
folklore says**, and **the draft methods with their acceptance/cost trade-offs**.

---

## Part 1: The Mechanism

### 1.1 The Loop

```mermaid
flowchart LR
    A["current context"] --> B["<b>Draft</b><br>propose k tokens<br><i>k cheap forward passes,<br>or one head, or a lookup</i>"]
    B --> C["<b>Verify</b><br>ONE target forward pass<br>over all k+1 positions<br><i>same weight read as one decode step</i>"]
    C --> D{"accept prefix<br>by rejection sampling"}
    D -->|"all k accepted"| E["emit k+1 tokens<br>(bonus token from the<br>target's own prediction)"]
    D -->|"reject at position j"| F["emit j tokens<br>+ 1 corrected token"]
    E --> A
    F --> A
```

Every verification step emits **at least one** token — the target's own prediction at the first
rejected position — so speculation can never be worse than plain decoding in *token count*. It can
only be worse in *time*, if drafting and verification together cost more than the tokens are worth.

### 1.2 Why It Is Exactly Lossless

This is not an approximation, and saying so precisely is worth a lot. Let $p$ be the target
distribution and $q$ the draft's, at a given position. Accept the drafted token $x$ with probability

$$
\min\!\left(1, \frac{p(x)}{q(x)}\right)
$$

and on rejection, resample from the residual distribution

$$
p'(x) = \frac{\max\!\left(0,\, p(x) - q(x)\right)}{\sum_{x'} \max\!\left(0,\, p(x') - q(x')\right)}
$$

The combined procedure produces tokens distributed **exactly** according to $p$. The proof is a
short case analysis on whether $q(x) \leq p(x)$, and the practical consequence is the important
part: **speculative decoding changes latency, never output quality.** A bad draft model lowers the
acceptance rate and therefore the speedup; it cannot make the output worse. That property is what
makes it deployable without a quality evaluation, unlike quantization.

(Greedy decoding is the degenerate case: accept iff the drafted token equals the target's argmax.)

---

## Part 2: The Arithmetic

### 2.1 Expected Tokens Per Verification

Model each drafted token as independently accepted with probability $\alpha$ — the empirical
acceptance rate. The number accepted before the first rejection is geometric, truncated at $k$, plus
the guaranteed bonus token:

$$
\mathbb{E}[\text{tokens per verify}] = \frac{1 - \alpha^{\,k+1}}{1 - \alpha}
$$

| $\alpha$ | $k=1$ | $k=2$ | $k=4$ | $k=7$ | $k=15$ | ceiling $\frac{1}{1-\alpha}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1.50 | 1.75 | 1.94 | 1.99 | 2.00 | 2.0 |
| 0.6 | 1.60 | 1.96 | 2.31 | 2.48 | 2.50 | 2.5 |
| 0.7 | 1.70 | 2.19 | 2.77 | 3.19 | 3.32 | 3.3 |
| **0.8** | 1.80 | 2.44 | **3.36** | 4.16 | 4.65 | 5.0 |
| 0.9 | 1.90 | 2.71 | 4.10 | 5.70 | 8.15 | 10.0 |

Two structural facts fall out and are worth stating:

- **There is a hard ceiling of $1/(1-\alpha)$ regardless of $k$.** At $\alpha = 0.7$ you cannot
  exceed 3.3× no matter how long you draft. **Acceptance rate, not draft length, sets the ceiling.**
- **Returns to $k$ die quickly.** At $\alpha = 0.8$, going from $k=4$ to $k=7$ buys 24% more tokens
  for 75% more draft work. The optimal $k$ rises with $\alpha$: roughly 2–4 at $\alpha = 0.6$, 6–8 at
  $\alpha = 0.8$, 12–16 at $\alpha = 0.9$.

### 2.2 The Speedup

With $c$ = cost of one draft step relative to one target step:

$$
\text{speedup} = \frac{\mathbb{E}[\text{tokens per verify}]}{1 + c\,k}
$$

| $\alpha$ | $k$ | $\mathbb{E}[\text{tokens}]$ | $c = 0.05$ | $c = 0.15$ | $c = 0.30$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6 | 4 | 2.31 | 1.92× | 1.44× | 1.05× |
| 0.7 | 4 | 2.77 | 2.31× | 1.73× | 1.26× |
| 0.8 | 4 | 3.36 | 2.80× | 2.10× | 1.53× |
| 0.8 | 8 | 4.33 | 3.09× | 1.97× | 1.27× |
| 0.9 | 8 | 6.13 | 4.38× | 2.79× | 1.80× |
| 0.5 | 4 | 1.94 | 1.62× | 1.21× | **0.88×** |

The bottom row is the warning: **a weak draft with a non-trivial cost is a net loss.** A 7B draft
model for a 70B target has $c \approx 0.1$; a 1B draft for an 8B target has $c \approx 0.12$ — the
ratio that matters is *bytes read*, not parameter count, and small models are less efficient per
parameter than the ratio suggests.

### 2.3 Why It Works: the Roofline Argument

Here is the part that "small model guesses, big model checks" leaves out. A verification pass over
$k+1$ tokens for one sequence:

| | Normal decode step | Verify step, $k = 4$ |
| :--- | ---: | ---: |
| Weight bytes read | $Pw$ | $Pw$ — **identical** |
| KV bytes read per sequence | $S \cdot \text{KV}_{\text{tok}}$ | $S \cdot \text{KV}_{\text{tok}}$ — **identical** |
| FLOPs | $2PB$ | $2PB(k+1)$ — **5×** |
| Arithmetic intensity | $B$ | $B(k+1)$ |
| Tokens produced | $B$ | up to $5B$ |

**The bytes are unchanged and the FLOPs go up 5×.** In the memory-bound regime that is free: the
extra arithmetic comes out of the idle 89%. This is the whole reason the technique exists, and it
also predicts exactly when it stops working — when the FLOPs stop being idle.

There is a second, less-quoted benefit visible in that table: **the KV read is amortized too.** A
verify step reads a sequence's entire KV cache once and may produce five tokens from it, where plain
decoding reads it five times. That makes speculation *more* valuable at long context, not less — the
opposite of what most summaries imply.

---

## Part 3: Where the Win Actually Erodes

### 3.1 The Theoretical Crossover Depends on Context Length

Speculation stops being free when the verify step becomes compute-bound. Setting compute time equal
to memory time:

$$
\frac{2PB(k+1)}{\pi} = \frac{Pw + B \cdot S \cdot \text{KV}_{\text{tok}}}{\beta}
\quad\Longrightarrow\quad
B^{*} = \frac{Pw/\beta}{\dfrac{2P(k+1)}{\pi} - \dfrac{S \cdot \text{KV}_{\text{tok}}}{\beta}}
$$

For Llama 3 8B on an H100 with $k = 4$:

| Context $S$ | Batch at which verify turns compute-bound |
| ---: | ---: |
| 128 | **63** |
| 512 | 78 |
| 2,048 | ~4,400 (i.e. never, in practice) |
| 4,096+ | never — KV traffic dominates at any batch |

And with $k = 7$ at $S = 2048$, $B^{*} \approx 97$ — **longer drafts move the crossover earlier**,
because they multiply the compute term while leaving the memory term alone.

The correct statement is therefore sharper than the folklore version:

> Speculative decoding stops paying when the step becomes compute-bound, which happens at **large
> batch *and* short context**. At long context the KV term keeps the step memory-bound at any
> feasible batch, and speculation additionally amortizes the KV read — so long-context serving is
> where it holds up best.

### 3.2 The Practical Erosions

The clean model above predicts a persistent win. Production reports of speculative decoding
underperforming at high load are real, and the causes are these — worth having ready, because
naming them is the difference between having a model and having judgement:

| Erosion | Mechanism | Mitigation |
| :--- | :--- | :--- |
| **Draft cost scales with batch** | The draft model reads its own weights *and* its own KV cache each draft step, so $c$ is not constant — it grows with $B$ and $S$ | EAGLE-style heads (no separate KV); n-gram (zero cost) |
| **Steps containing prefill are already compute-bound** | With chunked prefill, most steps on a loaded server carry thousands of tokens; there are no idle FLOPs to spend | Disable speculation above a load threshold |
| **Acceptance rate is traffic-dependent** | $\alpha$ measured on one workload does not transfer; code and structured output accept well, creative generation poorly | **Measure $\alpha$ in production**, not in a benchmark |
| **Speculation consumes KV slots** | $k$ extra positions per sequence must be allocated and freed | Lower $k$ or `max_num_seqs` |
| **Rejected work inflates variance** | A run of rejections produces a slow step; p99 ITL suffers more than p50 | Dynamic $k$ based on recent acceptance |

The single most important operational consequence: **adaptive speculation.** Modern engines disable
or shorten speculation when the batch is large or recent acceptance has been poor, precisely because
the win is regime-dependent. A configuration that helps at 1 QPS and hurts at 100 QPS is not a bug —
it is the arithmetic above, and the fix is to make $k$ a function of load.

---

## Part 4: The Draft Methods

| Method | Where drafts come from | Typical $\alpha$ | Cost $c$ | Extra memory | Best for |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Separate draft model** | A small same-family model | 0.6–0.8 | 0.08–0.15 | Full model + its KV | Any traffic; needs a matched tokenizer |
| **N-gram / prompt lookup** | Match recent tokens against the prompt, propose the continuation | 0.1–0.8, extremely traffic-dependent | **~0** | None | Summarization, editing, RAG, code completion — anything that copies from input |
| **Medusa** | Extra heads on the target predicting $t{+}2, t{+}3, \dots$ | 0.5–0.7 | ~0.05 | Small heads | No separate model available |
| **EAGLE / EAGLE-2/3** | An autoregressive head over the target's **hidden-state features**, not just tokens | **0.7–0.85** | ~0.05 | One small head | The current best acceptance-per-cost |
| **MTP (native)** | Multi-token-prediction modules trained into the model | 0.8+ | ~0.03 | Built in | DeepSeek-V3-class models |

### Why EAGLE Accepts Better

Worth being able to explain, because it shows what acceptance rate actually depends on. A separate
draft model sees only the token sequence, so its uncertainty is uncorrelated with the target's.
EAGLE's head runs on the target model's own **hidden states**, one layer's worth of the target's
internal representation, so it is drafting from nearly the same information the target will use.
Higher $\alpha$ at a fraction of a draft model's cost — and since $\alpha$ sets the ceiling of
$1/(1-\alpha)$, moving it from 0.7 to 0.8 lifts the ceiling from 3.3× to 5×.

### N-gram: Free, and Sometimes Enormous

Prompt lookup deserves emphasis because the cost is genuinely zero — it is a string match, no model
at all — and on the right traffic $\alpha$ is very high. For "rewrite this document with these
changes," most output tokens are copied verbatim from the input, so a lookup proposes them
correctly. On open-ended creative generation it proposes almost nothing and costs almost nothing.
**It is the highest expected-value thing to try first** on any editing, summarization or
code-completion workload.

### Tree Speculation

Instead of one chain of $k$ drafts, propose a *tree* of candidate continuations and verify all
branches in one pass using a tree-structured attention mask. For the same number of target forward
passes, expected accepted tokens rise, because a rejection at depth 2 can be rescued by a sibling
branch. The cost is more tokens per verify pass — more compute, which is exactly the resource
speculation was exploiting as free. Tree speculation is therefore an even more regime-dependent
version of the same trade: excellent at small batch, the first thing to switch off at large.

---

## Part 5: In Practice

```bash
# N-gram / prompt lookup — zero-cost drafting, try this first on editing traffic.
vllm serve meta-llama/Llama-3.1-70B-Instruct \
  --speculative-config '{"method":"ngram","num_speculative_tokens":4,
                         "prompt_lookup_max":8,"prompt_lookup_min":3}'

# EAGLE-style head.
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --speculative-config '{"method":"eagle","model":"yuhuili/EAGLE-LLaMA3.1-Instruct-8B",
                         "num_speculative_tokens":4}'

# The metric that decides whether any of this is working.
curl -s localhost:8000/metrics | grep spec_decode
# acceptance rate = num_accepted_tokens_total / num_draft_tokens_total
```

| Concern | File | Symbol |
| :--- | :--- | :--- |
| Speculative config and validation | `vllm/config.py` | `SpeculativeConfig` |
| N-gram proposer | `vllm/v1/spec_decode/ngram_proposer.py` | `NgramProposer.propose` |
| EAGLE draft head | `vllm/v1/spec_decode/eagle.py` | `EagleProposer` |
| Acceptance accounting | `vllm/v1/spec_decode/metrics.py` | `SpecDecodingStats` |
| Rejection sampling | `vllm/v1/sample/rejection_sampler.py` | `RejectionSampler` |

**Measure the acceptance rate before and after any change.** It is the one number that determines
whether the feature is helping, it is traffic-dependent, and it is cheap to log. A deployment
running speculation without tracking $\alpha$ has no idea whether it is paying for it.

!!! quote "Say this out loud"
    Speculative decoding works *because* decode is memory-bound. A verification pass over $k+1$
    tokens reads exactly the same weights and the same KV cache as a one-token decode step, so the
    extra FLOPs come out of the ~89% of the chip that was idle at batch 32 — it converts spare
    arithmetic into tokens. Expected tokens per verify is $(1-\alpha^{k+1})/(1-\alpha)$, capped at
    $1/(1-\alpha)$, so acceptance rate sets the ceiling and draft length only approaches it: at
    $\alpha = 0.8$ and $k = 4$ that is 3.36 tokens per pass, about 2.8× after a 5% draft cost. It
    stops paying when the step becomes compute-bound, which needs $B(k+1)$ above the ridge point —
    around batch 63 at short context, but essentially never at 2K or longer, because KV traffic keeps
    the step memory-bound and speculation amortizes that read too. In production the erosion comes
    from draft cost growing with batch and from steps that contain prefill being compute-bound
    already, which is why engines make $k$ adaptive to load.

---

## Common Follow-Up Questions

**1. Why does speculative decoding work at all? Isn't it doing more total work?**
Yes, and that is the point. It does up to 5× the arithmetic per step while reading exactly the same
bytes, and decode is bound by bytes, not arithmetic — at batch 32 an H100 is using ~11% of its
FLOPs. Speculation converts idle arithmetic into tokens. On a compute-bound workload the same trick
would be a straight loss, which is why it is a decode technique and never a prefill one.

**2. Compute the speedup for a 4-token draft with 80% acceptance and a draft costing 5% of the
target.**
Expected tokens per verify is $(1 - 0.8^5)/(1 - 0.8) = (1 - 0.328)/0.2 = 3.36$. Total cost per verify
in target-step units is $1 + 4 \times 0.05 = 1.2$. Speedup $= 3.36/1.2 = 2.8\times$. Also worth
noting the ceiling: $1/(1-0.8) = 5\times$, so even infinite draft length could not exceed 5×, and
$k=4$ already captures two-thirds of what is available.

**3. When does speculative decoding stop paying off?**
When the verify step becomes compute-bound, i.e. $B(k+1)$ exceeds the ridge point after accounting
for KV traffic. For an 8B model on an H100 with $k=4$ that is around batch 63 at 128-token context,
about 78 at 512, and effectively never at 2K or beyond — because KV traffic keeps the step
memory-bound. In production the practical erosions arrive earlier: draft cost grows with batch since
the draft has its own KV cache, and on a loaded server most steps contain prefill tokens and are
already compute-bound. The engineering answer is adaptive $k$ that falls with load.

**4. Does speculative decoding change the output distribution?**
No, and provably so. The modified rejection-sampling scheme accepts a drafted token with probability
$\min(1, p/q)$ and, on rejection, resamples from the normalized $\max(0, p - q)$; the composition
produces samples distributed exactly as the target would. A poor draft lowers acceptance and
therefore the speedup, but never the quality. That is why speculation ships without a quality
evaluation while quantization cannot.

**5. Draft model, Medusa, or EAGLE?**
EAGLE for most cases: its head runs on the target's own hidden states rather than on tokens alone,
so its uncertainty is correlated with the target's, giving acceptance around 0.8 at roughly 5% of a
draft model's cost. Medusa's heads predict independent future positions, so acceptance degrades with
depth. A separate draft model is the fallback when no head is available and requires a matched
tokenizer plus its own KV cache, which makes $c$ grow with batch. On editing, summarization or RAG
traffic, try n-gram lookup first — it is free and can beat all of them.

**6. Our acceptance rate is 45%. What do you do?**
First check whether the draft and target are actually aligned: mismatched tokenizers, different
instruction tuning, or a draft from a different family all produce exactly this. Then look at the
traffic — 45% is normal for open-ended creative generation and low for code or structured output, so
the answer may be that this workload is not a speculation candidate. At $\alpha = 0.45$ the ceiling
is $1/0.55 = 1.8\times$, and after draft cost the realistic gain is under 1.5×, so if the draft costs
more than about 10% of the target you are close to break-even. Either switch to EAGLE, shorten $k$
to 2, or turn it off.

**7. Why does a longer draft not always help?**
Two reasons. Expected tokens saturate at $1/(1-\alpha)$, so each additional draft token contributes
$\alpha^{k+1}$ — geometrically decreasing — while costing a full draft step. And the verify pass
carries $B(k+1)$ tokens, so a longer draft pushes the step toward compute-bound sooner: at 2K
context, $k=4$ stays memory-bound essentially forever while $k=7$ crosses over around batch 97. The
optimal $k$ therefore rises with acceptance and falls with batch size.

**8. Speculation helps at low QPS and hurts at high QPS. Is that a bug?**
No, it is the arithmetic. At low QPS the batch is small, the step is deeply memory-bound, and the
idle FLOPs are free. At high QPS the batch is large, most steps contain prefill chunks and are
compute-bound, and the draft model's own memory traffic has grown with the batch — so speculation is
now displacing real work instead of filling idle capacity. The correct response is to make it
load-adaptive: reduce $k$ as batch rises and disable it above a threshold, which is what production
engines do.
