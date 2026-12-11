# S5 adversarial review: thread T10 (answer-discriminating error, C-0039 and its child claims)

## Summary

I reviewed six claims. C-0039 is the parent: at 5.155 and 5.762 GiB, the knapsack is supposed to have more total final-hidden-state error than `s0le` (the J-search pick) but less error along the directions that separate the answer token from its top competitors. The other five are children of that claim. C-0057, C-0058 and C-0059 ask which competitors the knapsack protects. C-0060 says confidence strata explain the effect. C-0062 says outlier positions or channels explain it.

**Verdict: KILL all six.** The parent's own experiment has already run. E-0011 (projection of the decision-position error onto the gold-minus-competitor span) finished, and its executor report gives the registered metric as **0 of 2** target budgets [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/exec_report.md].

- **The premise fails.** The knapsack has *lower* total error than `s0le` at both targets, and its projected error ranks the arms the same way as total error.
- **The archive agrees on prose.** The rank-1 version of the same quantity is the top-two gap error dm². It ranks the knapsack worse than `s0le` in every confidence quartile at both targets [OBS:/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_H1q.jsonl].
- **The children have nothing to explain.** All five assume a "higher total, lower projected" reversal on prose. That reversal was not observed anywhere, and E-0011 measured no prose positions at all.

Confidence: high for C-0057 to C-0062. For C-0039 it is high but still needs the formal S8 audit of E-0011, which costs 0 GPU-h.

**Procedural note.** None of the focus claims is a `kind: solution` entry; all six are hypotheses. I reviewed them as the thread's candidates because they are what the engine put in focus. Thread T10 has not produced a search metric or method that could be tested against the charter goal [OBS:knowledge/claims.jsonl].

---

## 0. Evidence the previous round did not have

The iteration-31 synthesis treated E-0011 as "still running" and listed the archived top-two gap ordering for this pair as "unknown." Both are now available at zero cost.

### 0.1 E-0011 result (executor report, not yet audited)

**Setup.** E-0011 used 201 synthetic base prompts × 4 orders. Half are `cls` prompts (in-context word→letter classification) and half are `kv` prompts (retrieve a code word from 240 records). Measurements are taken at the single answer position of each prompt. The span is built from FP16's top 5 non-gold competitors against the **gold** token. Energies are squared norms of the post-RMSNorm hidden-state error, and 95% intervals come from a paired bootstrap over base prompts. All known-answer fixtures passed: FP16 against itself gives 0, planted in-span noise keeps fraction 1, and isotropic noise gives 0.00121 against the expected 5/4096 [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/summary.json].

| Budget (GiB) | Projected error, knapsack − s0le [95% CI] | Total error, knapsack − s0le [95% CI] | Archived verdict: knapsack − s0le |
|---|---|---|---|
| 4.548 (control) | +8.75 [+6.76, +10.74] | −966 [−1159, −773] | −1.31 (knapsack loses) |
| **5.155** | −5.29 [−7.49, −3.10] | **−869 [−1396, −321]** | +0.87 |
| 5.357 (control) | −5.26 [−6.32, −4.28] | −80 [−125, −39] | −0.74 |
| **5.762** | −0.33 [−0.74, +0.09] | **−31 [−57, −4]** | +1.06 |

[OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/summary.json] [OBS:knowledge/claims.jsonl C-0001]

**By task family** (point estimates only, no intervals computed; descriptive):

| Family, budget | Total error, knapsack / s0le | Projected error, knapsack / s0le |
|---|---|---|
| `cls`, 5.155 | 4840 / 2311 | 19.9 / 16.1 |
| `cls`, 5.762 | 702 / 673 | 4.78 / 4.43 |
| `kv`, 5.155 | 2759 / 7129 | 9.6 / 24.3 |
| `kv`, 5.762 | 1218 / 1311 | 3.98 / 4.99 |

- In `cls`, where FP16 accuracy is 0.955, the knapsack has the higher total error that C-0039 assumes. But its projected error is *also* higher at both targets. That is the claim's own falsifier: "in-subspace error energy ranks the knapsack worse than s0le at either target budget."
- In `kv`, the knapsack has lower error on both measures.
- The pooled "knapsack lower projected error" at 5.155 therefore comes mostly from `kv`. FP16 is correct on only **0.144** of `kv` prompts, so for most of them the gold-minus-competitor span is not FP16's decision direction [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/summary.json] [INFER].

### 0.2 Archived top-two gap error on prose (the rank-1 case of C-0039)

Arm mapping: the knapsack at budget index b is `finals#(2b+1)` [OBS:context/PROJECT_recent.md, and the ARMS map in tests/rloop/e0011_proj_v3.py].

The table gives dm², the squared change in the FP16 top-1 minus top-2 logit gap, measured on the last 512 tokens of the 16 gov_report documents. Q1 is the least confident quartile and Q4 the most confident.

| Budget | dm², knapsack / s0le | Ratio | Q1 | Q2 | Q3 | Q4 | Total centred-logit error (TR) ratio |
|---|---|---|---|---|---|---|---|
| 5.155 | 3.758 / 3.226 | **1.165** | 2.00 / 1.61 | 1.78 / 1.66 | 2.34 / 2.21 | 8.91 / 7.41 | 1.062 |
| 5.762 | 1.734 / 1.506 | **1.152** | 0.83 / 0.72 | 0.79 / 0.66 | 0.94 / 0.92 | 4.38 / 3.72 | 1.033 |

[OBS:/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_H1q.jsonl] [OBS:context/PROJECT_recent.md (TR values 12-02 04:24)]

On prose, the knapsack's excess error along the top answer-discriminating direction is **larger** than its excess total error: about 16% versus about 6% at 5.155, and 15% versus 3% at 5.762. That is the opposite of C-0039 [INFER].

Caveats:
- This is one quantized model per arm with no interval.
- dm² is rank-1 and in logit units, while C-0039 uses rank 5 in hidden-state units. Section 1.2 shows the two are proportional at rank 1.
- `s0le` was selected by minimizing J on these same 16 documents. Any fidelity reading on those documents is biased in `s0le`'s favour (a winner's-curse effect) [INFER]. This weakens the prose evidence, but it does not rescue C-0039, because E-0011 used fresh synthetic prompts and still found no reversal.

---

## 1. C-0039: Error projected onto answer-discriminating directions

**Claim.** At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than `s0le` but smaller error in the span of answer-minus-competitor unembedding differences.

### 1.1 Closest existing work

- **Task-based quantization in signal processing.** This literature designs quantizers to minimise distortion of a task-relevant linear function of the signal, not of the signal itself. That is the same idea: error matters only through its projection onto the task subspace [FACT:arXiv:1807.08305] (Hardware-Limited Task-Based Quantization, Shlezinger, Eldar and Rodrigues; survey [FACT:arXiv:2002.04290]).
- **Recent LLM work on top-1/top-2 gaps.** These items appeared in this session's search results; I have not read the full texts:
  - [FACT:arXiv:2608.26926] (A Layer Importance Metric for Quantization Accounting for the Speed-Quality Trade-off in Autoregressive Models). Per the search summary, it tracks the error in the top-1 minus top-2 logit gap under quantization, using top-5 tokens.
  - [FACT:arXiv:2609.26621] (Greedy Decoding Is Not Precision-Invariant: Cross-Precision Output Divergence in LLM Inference). Per the search summary, it argues that a rank-k token can only be promoted to rank 1 if the perturbation exceeds the rank-1 to rank-k gap, and that K = 2 sufficed in its experiments.
- **Curvature-weighted sensitivity** for mixed-precision allocation [FACT:arXiv:1905.03696] (HAWQ) and [FACT:arXiv:1911.03852] (HAWQ-V2). The output-side analogue of these is a softmax-Fisher-weighted logit error, which belongs to the J family.
- **Project graveyard:**
  - G-0087 (H1 margin-quartile dm²; descriptive, Q3 was chosen post hoc).
  - G-0001 (approximately 70 margin, flip and confident-token reweightings).
  - G-0047, G-0048 and G-0049 (Bayes greedy-action regret, margin shift and margin crossing).
  - G-0086 (margin erosion).
  - G-0085 (TR, total centred-logit error) [OBS:knowledge/graveyard.jsonl].

### 1.2 Mathematical equivalence: FATAL for the "FP16 scores do not separate" clause

The output head is linear in the post-norm state h. So for each competitor c, the exact gap change is δ_c = (w_gold − w_c)ᵀe, which gives δ = Ve. With P = V⁺V:

‖Pe‖² = δᵀ(VVᵀ)⁻¹δ

In words, C-0039's metric is the **Mahalanobis norm of the top-5 gap-change vector**. The weighting matrix is the Gram matrix of the unembedding differences. At rank 1 it reduces to δ²/‖w_g − w_c‖², which is H1's dm² divided by a fixed per-token constant [INFER].

TR is also a quadratic form in the same error e: eᵀWᵀCWe, where C is the centring matrix. So C-0039 is a reweighted FP16-fidelity reading from the margin family. It is not a separate mechanism. The charter already records that every fidelity-to-FP16 reading on prose ranks the knapsack below `s0le` at the targets [OBS:CHARTER.md §6]. As a *selector*, it would be a re-proposal of G-0087 and G-0001 with no met `revive_if` [OBS:knowledge/graveyard.jsonl].

### 1.3 Mechanism check: FATAL

- **Decision positions (E-0011).** The premise "knapsack has larger total error" is false at both targets, with intervals excluding zero. Projected error ranks the arms the same way as total error, which is the claim's registered falsifier [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/summary.json].
- **The `cls` family**, the only one where FP16's gold is FP16's actual decision, shows the other falsifier directly: the knapsack's projected error is worse at both targets [OBS:same].
- **Prose (archive).** At rank 1, the knapsack's projected error is worse in every quartile, and its relative excess is larger than its total-error excess [OBS:Qwen3-8B_H1q.jsonl].

### 1.4 Confounders: FIXABLE, but none rescues the claim

- **`kv` labels.** FP16 accuracy on `kv` is 0.144, so for most `kv` prompts the span is anchored on a token FP16 does not predict. This drives the pooled 5.155 projected advantage [INFER].
- **Single model draws.** There is one quantized model per arm, so draw-to-draw variance is unestimated. Thread T04 owns that question [OBS:knowledge/claims.jsonl C-0032].
- **In-sample bias on prose.** The prose archive is in-sample for `s0le`, as noted in §0.2 [INFER].

### 1.5 Trivial baselines and significance

- **Total error already does better on the targets.** At both target budgets, total error alone orders knapsack ahead of `s0le` on E-0011. That matches the verdict sign at the targets, without any projection.
- **Across all four budgets, projected error is ahead by one budget.** Projected error matches the verdict sign at 4.548, 5.155 and 5.762 (the last by point estimate only), but misses 5.357. Total error misses both 4.548 and 5.357. This is one budget difference, from one model per arm, at a single decision position [OBS:summary.json] [INFER].
- **Significance is capped even if the claim were true.** C-0003 records that a benchmark oracle over the five knapsack-independent arms still loses to the knapsack by 1.01 and 0.92 macro points at the targets. So a metric matters only together with a new candidate generator, which thread T07 owns [OBS:knowledge/claims.jsonl C-0003].

**Cheapest experiment that could invalidate the whole idea.** It has already run (E-0011, 3.69 GPU-h). What remains is the S8 audit (0 GPU-h), plus per-family paired intervals from `results/per_prompt.csv` (CPU minutes) to make the `cls`-only falsification formal.

**Verdict: KILL** once the E-0011 audit confirms the numbers. Apply E-0011's decision row 2: "projected error ranks the arms like total error at a target" is recorded as the registered counterevidence.

---

## 2. C-0057: Current competitors receive extra protection

- **Conditional premise unmet: FATAL.** The claim is explicitly conditional on "E-0011 establishing higher total error but lower own-competitor projected error for knapsack." E-0011 found lower total error at both targets [OBS:summary.json]. The claim is now vacuous.
- **Design mismatch: FATAL for E-0018 as preregistered.** E-0018 (matched competitor substitution) assumes many prose prefixes per document, so that donors can come from the same document with the same leading token. E-0011 stores **one** decision position per prompt order. The probe and its arrays have shape [201, 4, 4096] [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0011_proj_v3.py]. The only same-"document" donors are the other three orders of the same base prompt, which share the gold token and mostly share the competitor vocabulary (the same 24 letters or the same code-word list). After identical sets are excluded, donor coverage will be degenerate. "Same FP16 leading token" is also undefined where FP16 is wrong (86% of `kv` prompts) [INFER].
- **Closest prior work.** G-0084 (spectral S, repeated centred-logit error direction): structure in the error direction added nothing over a trace control [OBS:knowledge/graveyard.jsonl].

**Cheapest invalidation.** Already met: E-0018's decision row 1 ("parent meets its falsifier at either budget → stop") applies.

**Verdict: KILL.** Cancel queued E-0018 (0 GPU-h preregistered, so this frees a queue slot only).

## 3. C-0058: Protection follows the leading token

- **Presupposes an unmeasured advantage: FATAL.** The claim assumes "the knapsack's hypothesized projected-energy advantage over s0le" on *prose*. No post-norm prose measurement exists. The only prose proxy (dm², §0.2) shows a projected *disadvantage* [OBS:Qwen3-8B_H1q.jsonl].
- **Unfalsifiable as written: FIXABLE in principle, moot in practice.** The falsifier depends on "a prospectively specified tolerance" that was never specified [OBS:knowledge/claims.jsonl C-0058].
- **Equivalence.** Every row of V contains w_gold. A leading-token effect is the component of e along w_gold that survives differencing. That is already part of the top-two gap change in dm² [INFER].

**Verdict: KILL.**

## 4. C-0059: Protection spans shared plausible tokens

- **Same unmet premise as C-0058: FATAL.**
- **Its second prediction is conditional.** "A fixed plausible-token set retains the advantage *if* vocabulary-tail dilution explains the aggregate gap error" cannot fail as stated.
- **Closest prior work.** G-0001 (confident-token restrictions and plausible-set reweightings of fidelity) [OBS:knowledge/graveyard.jsonl]. A "fixed plausible set" projector applied to prose is a support-restricted fidelity reading, which falls under the charter's J-variant exclusion if it is used as a metric [OBS:CHARTER.md §3].

**Verdict: KILL.**

## 5. C-0060: Confidence strata explain pooled projection

- **The thing to be explained is gone: FATAL.** No "higher total, lower projected" reversal exists anywhere to be decomposed [OBS:summary.json].
- **Archive meets its falsifier in substance.** The falsifier is "higher knapsack total error in confident quartiles." On prose, the knapsack has higher *top-two gap* error in Q3 and Q4 at both targets: 2.34 vs 2.21 and 8.91 vs 7.41 at 5.155; 0.94 vs 0.92 and 4.38 vs 3.72 at 5.762. That is gap error, not total error. Per-quartile TR has not been extracted (cheapest check: read it from the TR probe output, if it is stored per token) [OBS:Qwen3-8B_H1q.jsonl] [INFER].
- **Repeat of graveyard items.** It repeats G-0087 (margin-quartile split, post hoc) and the Nov-15 confidence-bin diagnosis, with no `revive_if` met. Its tolerance was never fixed [OBS:knowledge/graveyard.jsonl].

**Verdict: KILL.**

## 6. C-0062: Extreme observations determine total error

- **Premise false where it is measurable: FATAL.** The claim explains the knapsack's "excess total post-normalization error." On the only post-norm data, the knapsack has *less* total error at both targets [OBS:summary.json]. On prose, the excess exists only at logit level (TR) [OBS:context/PROJECT_recent.md].
- **Arbitrary constants: FATAL under the charter.** "Top 1% of positions" and "eight largest channels" are hand-tuned constants. A trimmed fidelity score is a tail-mean variant, which the charter excludes [OBS:CHARTER.md §3].
- **No link to the verdict.** Even if the claim were true, trimming changes the aggregation of a fidelity score. It says nothing about why the knapsack wins scored decisions [INFER].

**Verdict: KILL.**

**Same-parent claims outside focus.** C-0061 (document sampling obscures orderings) is already contradicted: E-0011's intervals exclude zero for total error at both targets. C-0063 (slower key/value accumulation) cannot be tested with one decision position per prompt, and no long-context post-norm data exists. I recommend parking both with the parent [OBS:summary.json] [INFER].

---

## Verdict table

| Claim | Fatal issues | Cheapest invalidating experiment | Verdict |
|---|---|---|---|
| C-0039 | Premise fails on E-0011; projected ranks like total; `cls` shows projected worse; prose rank-1 archive worse in every quartile; metric is a Mahalanobis margin-family fidelity reading | Audit E-0011 (0 GPU-h), plus per-family CIs from `per_prompt.csv` | **KILL** (after audit) |
| C-0057 | Conditional premise unmet; E-0018 needs prose donors E-0011 never stored | E-0018 decision row 1, already met | **KILL**; cancel E-0018 |
| C-0058 | Presupposes an unmeasured prose advantage; tolerance never specified | none needed | **KILL** |
| C-0059 | Same premise; conditional prediction; plausible-set reading is a J-variant | none needed | **KILL** |
| C-0060 | Explanandum gone; repeat of G-0087; archive shows confident-quartile excess | per-quartile TR read (0 GPU-h) | **KILL** |
| C-0062 | Premise false on post-norm data; arbitrary trims; no verdict link | none needed | **KILL** |

## Notes for other threads

- **Validity flag for T11 (E-0012 shuffle agreement).** E-0012 uses the same frozen manifest. FP16 accuracy on its `kv` family is **0.144**, against 0.207 for the knapsack and 0.056 for `s0le` at 5.155 [OBS:summary.json]. Shuffle agreement on `kv` will be dominated by agreement on wrong answers, which bears directly on C-0050 (repeated wrong answers carry the agreement excess). The manifest's `kv` prompts may be malformed for Qwen3, for example a missing chat template or the format of the first answer token. Cheapest check: inspect 5 FP16 `kv` argmax tokens (0 GPU-h, from `fp16.npz` PRED).
- **For T09 (C-0041, compression corrects FP16 reference errors).** On E-0011 `kv`, the knapsack exceeds FP16 accuracy (0.207 vs 0.144) at both targets. This is a new benchmark-free instance of an arm beating its own reference [OBS:summary.json].
- **For T11, descriptive only.** On prompts where lower projected error and higher shuffle agreement favour different arms, the projection-favoured arm is more often correct at all four budgets (for example +0.34 [+0.27, +0.41] at 5.155). Projected error is a linearised gold margin, so this is close to tautological. It should not be read as support for C-0039 [OBS:summary.json] [INFER].

## Parking lot

- **A possible signed-margin reading at 4.548.** At 4.548, E-0011 shows the knapsack with higher projected error despite lower total error, matching its verdict loss there [OBS:summary.json]. A signed-margin version of this would be a margin-family selector (graveyard G-0047 to G-0049, G-0086 and G-0087). It would need a new mechanism and a met `revive_if` before it could be proposed [SPEC].

**Refs located this session:**
- arXiv:1807.08305, Hardware-Limited Task-Based Quantization
- arXiv:2002.04290, Task-Based Quantization with Application to MIMO Receivers
- arXiv:1905.03696, HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision
- arXiv:1911.03852, HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks
- arXiv:2608.26926, A Layer Importance Metric for Quantization Accounting for the Speed-Quality Trade-off in Autoregressive Models (content per search summary only)
- arXiv:2609.26621, Greedy Decoding Is Not Precision-Invariant: Cross-Precision Output Divergence in LLM Inference (content per search summary only)

Sources: [arxiv.org/abs/1807.08305](https://arxiv.org/abs/1807.08305v2) · [arxiv.org/pdf/2002.04290](https://arxiv.org/pdf/2002.04290) · [arxiv.org/pdf/1905.03696](https://arxiv.org/pdf/1905.03696) · [arxiv.org/pdf/1911.03852](https://arxiv.org/pdf/1911.03852) · [arxiv.org/pdf/2608.26926](https://arxiv.org/pdf/2608.26926) · [arxiv.org/pdf/2609.26621](https://arxiv.org/pdf/2609.26621)