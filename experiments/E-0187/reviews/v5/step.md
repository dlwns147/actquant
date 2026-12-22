# E-0187 step 5: which state error lengthens the reasoning (plan for review, 2026-12-22)
## Known (634 fresh items, same prompts, seeds, cap)
- acc / cap %: exact 92.4 / 7.4, HX1017+quad 83.8 / 14.5, Q9 82.0 / 17.8. On the 501 items all three close, accuracy is 98.6-99.8 % and mean length
  4,476 / 5,590 / 5,755 tokens. The loss is mostly longer reasoning that meets the cap.
- Q9 cuts forced-window KL 2.1x (S) to 2.4x (T) against HX and does not shorten reasoning. Its read error vs HX by width (T): 2 bit 0.94, 3 bit 0.66,
  4 bit 0.46, 6 bit 0.25, 8 bit 0.13. So the error both arms share sits mostly in the 421 two-bit heads (of 768).
## Hypotheses
- H-2BIT: error of the 2-bit heads lengthens reasoning. It explains why Q9 changes KL but not length.
- H-WIDE (rival): error of the wider heads does it. Step 4 points here for closing: exact wide heads raised p(</think>), exact 2-bit heads lowered it.
- H-ANY (rival): any error above a small level does it, from either group.
- H-EARLY vs H-LATE (Codex read a2): the damage is done by the first ~4k tokens and is not undone by an exact state later, or it needs the error to continue.
## Arms (free generation to 16,384, HX kernel, quad, PW queue, KIVI K3, L40S; existing EE / HX rows are the references). Diagnostic: NOT equal memory.
- P2: 2-bit heads raised to 8 bit, others as HX1017. PW: every wider head raised to 8 bit, 2-bit heads as is. A8: all heads 8 bit (check that 8 bit ~ exact).
  Only plan files change; no new kernel code.
- L4: HX1017, quantisation stopped at generated token 4,096 (existing driver action stopq by schedule; the state keeps the error it has). Rows run only
  for items whose HX text is longer than 4,096; the other items keep their HX outcome, which is identical by construction (checked: the first 4,096
  tokens of L4 must equal the HX row; if under 90 % of rows match, L4 is compared as an unpaired-prefix arm and said so).
## Outcomes (paired item bootstrap, 10,000, rng 0; pooled and per task)
Primary: truncated length min(n, 16,384); shown with cap rate and accuracy. Recovery R(X) = (len_HX - len_X) / (len_HX - len_EE), CI by the same bootstrap.
Gate: R(A8) CI lo > 0.5, else 8 bit is not a stand-in for exact and P2 / PW are read only as "8-bit" arms.
- 2BIT: R(P2) - R(PW) CI > 0.  WIDE: CI < 0.  BOTH_NEEDED: CI contains 0 and R(P2) + R(PW) < 0.7.  EITHER: CI contains 0 and the sum >= 0.7.
- EARLY: R(L4) CI hi < 0.5 of what remained possible (computed only over items longer than 4,096 in HX).  LATE: CI lo > 0.5.  else UNRESOLVED.
Three primary contrasts (group, timing, gate): each reported, no correction, stated.
## What each result changes
- 2BIT: the budget question becomes how to cut 2-bit error at equal bytes (Q9 does not); a cost must be fitted to length, not KL.
- WIDE: Q9's remaining wide-head error or its commit pattern matters; look at Q9 by width.
- BOTH_NEEDED: no head-group price; per-head additivity is in doubt and allocation by summed prices loses its basis.
- EARLY: protect the state at the start of generation. LATE: adaptive precision late in a long generation is possible.
## Limits
Raising 421 heads to 8 bit adds more bytes than raising 347 mixed ones: a group effect is not a per-byte effect. HX plan only. Same 634 items were
used to form the hypotheses about length, so a positive result needs fresh items before it is a claim.
## Cost
~1.8 GPU-h per full arm (EE measured ~1.7), L4 ~1.3: ~6.7 GPU-h. Used 27.7 of 34 -> raise to 40. Smoke: 2 rows, 64 tokens per plan.
## From the inputs
Codex read a2 asked for timing before a head group; its test on Q9 prefixes at 4k and 8k is run here on HX at 4k (the incumbent; Q9 needs new driver
code). Group and timing run together because they answer different questions and share all references.


## Ideas round i2 (blind authors' answers)

### decision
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
