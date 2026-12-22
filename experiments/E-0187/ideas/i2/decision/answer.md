## 1. Evidence

Huang, Huang and Yin allocate GDN head widths using gradient-weighted quantization residuals. Their PW-S8 queue preserves recent writes but re-encodes the old state every step. On Qwen3.5-4B, GGA@4 scores 50.92% across seven tasks, GGA@4+PW-S8 scores 69.83%, and GGA@6 scores 71.83%. These comparisons establish the importance of allocation and write maintenance without identifying which errors prevent correct termination. [GGA, §§4.2–4.3, Table 2 and Algorithm 1](https://arxiv.org/pdf/2610.39931).

Haller, Laitenberger and Akbik already defer recurrent-state rounding. On Qwen3.5-4B, their eight-token PACE-4/8 with an INT8 buffer scores 80.8% at 6.44 resident bits/value, versus 79.1% with the mixed buffer at 6.82 bits/value. The ordering reverses on their three larger backbones. Periodic encoding therefore has published precedent, and buffer precision alone does not explain task performance. [PACE, Table 1 and §7.3](https://arxiv.org/pdf/2610.29545).

Our Q9 and HX1017+quad occupy 6,997,760 state bytes each. Q9 reduces forced-window KL from 0.0213 to 0.0089 on T and 0.0189 to 0.0100 on S. Its measured error ratio relative to HX ranges from 0.94 at two bits to 0.13 at eight bits on T. The replay model incorrectly predicts 1.81 at two bits, blocking allocation analysis (`question.md:15–16,30`).

On 634 fresh generations, Q9 nevertheless scores 82.02% versus HX’s 83.75%. Q9 incurs 21 additional caps and ten fewer finished errors (`results/stage2_fresh.json:3–32`). All 33 HX-only correct outcomes are Q9 caps (`question.md:38`).

The intervention evidence is particularly informative. On HX closing prefixes, making Q9’s two-bit heads exact **reduces** closing log-probability by 0.469, whereas making its wider heads exact **increases** it by 0.390. On Q9’s own unclosed texts, integrated closing log-hazard relative to exact is +0.097 for Q9 and +0.953 for HX. Neither comparison establishes a free-generation causal effect (`question.md:43,45`).

## 2. Gap

**Does recurrent-state precision change correct termination primarily through the probability of emitting `</think>` on an otherwise unchanged reasoning path, or through the reasoning path that reaches that decision?**

This determines whether a per-head width model can legitimately price signed changes in closing probability. The opposing interventions establish that reducing state error can move closing probability in either direction. The existing measurements cannot tell whether those movements occur at opportunities where answering would succeed. The published comparisons above report downstream performance without isolating that distinction.

The observed oracle ceiling for repairing Q9’s HX-only losses while preserving every Q9 success is 33/634 = **5.21 accuracy points**, comprising 9.09 points on MATH and 4.58 on Zebra. Recovering twelve outcomes would reverse the pooled point estimate. The paired accuracy interval is −4.10 to +0.63 points, approximately ±2.37 points around the estimate (`question.md:38`; `results/stage2_fresh.json:3–32`). The achievable gain from changing widths is **unknown**.

## 3. Hypothesis and decisive measurement

**Hypothesis.** HX’s additional closing probability directly rescues otherwise unfinished reasoning often enough to explain its accuracy advantage, although some additional closures produce incorrect answers. The signed effect of state error on closing therefore matters independently of its magnitude. This predicts both fewer caps and more finished errors, as observed above.

**Strongest rival.** HX changes ordinary reasoning-token choices, thereby reaching more answerable prefixes. Its elevated closing probability on forced text is incidental or prematurely ends unsuccessful reasoning. A single equal-byte width exchange already produces divergent sampled paths on every tested long trace (`tried.md:40`). Exact state also stopped more frequently than HX in E-0185 despite the forced-text hazard ordering (`question.md:45`).

**Cheapest discriminating intervention.** On independent calibration items, couple Q9 with a diagnostic sampler that substitutes only HX’s post-temperature, post-top-k/top-p closing probability. Run both state representations on the same generated prefix. Let \(q_t,h_t\) be their respective normalized probabilities of `</think>`. Draw one common uniform variate for closing and another for a token from Q9’s conditional nonclosing distribution. The control closes when \(U_t<q_t\), the intervention when \(U_t<h_t\). After closing, generate the answer with Q9 unchanged. Preserve EOS, the original cap and the task scorer. Branch computation only when the closing decisions disagree.

First perform a cheaper feasibility check on saved unclosed Q9 paths, labelled diagnosis only. Conditional on the observed Q9 nonclosures, the probability of at least one earlier intervention close is

\[
R_i=1-\prod_t\left(1-\frac{(h_t-q_t)_+}{1-q_t}\right).
\]

This follows because the shared uniform conditional on Q9 continuing is uniform on \([q_t,1]\). Use actual sampler probabilities throughout. Summing \(R_i\) over the 33 HX-only successes bounds expected rescues on those cases even if every induced answer is correct. If the sum is at most eleven, that route alone cannot reverse the observed deficit. Saved probability availability and replay cost are unknown (`question.md:43–45`).

For the prospective test, score complete paired generations, including newly wrong answers. Report accuracy, caps and finished errors separately by task. Include an identical Q9-to-Q9 substitution control and the reciprocal HX-with-Q9-closing intervention. Smoke-test one item, measure throughput, then size within 64 GPU-hours on the same approved GPU type (`CHARTER.md:115–122,135–136`; `user_words.md:147`).

Retire the direct-closing explanation as sufficient if its paired upper confidence bound excludes recovery of the matched HX advantage. A cap reduction accompanied by equally many additional wrong answers also defeats its use as a width objective.

## 4. Decision

Stop at the intervention. No recorded individual equal-byte head exchange yet demonstrates that increasing closing probability improves correct completion. The aggregate exact-head interventions cannot establish such an ordering. Proposing a width allocator now would repeat the unsupported transfer in `tried.md:25,27` and the expensive per-head rollout approach in `tried.md:41`. The measurement above decides whether deriving a signed closing cost is warranted before committing to that search.