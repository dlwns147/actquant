# Synthesis: iteration 34, stage S5 (adversarial review), thread T10 (error projected onto answer-discriminating directions)

## Summary

This stage reviewed six hypotheses: C-0039 and five children of it. C-0039 says the knapsack allocation has more total final-hidden-state error than `s0le` but less error along directions that separate the answer token from its top competitors. `s0le` is the allocation picked by searching to minimize J, the original average next-token divergence from the 16-bit floating-point (FP16) reference, on prose. The children are C-0057 (current competitors get extra protection), C-0058 (protection follows the leading token), C-0059 (protection extends to plausible tokens shared across prefixes), C-0060 (FP16 confidence strata explain the pooled projection) and C-0062 (a few extreme positions or channels drive the excess total error).

Candidate B found that the parent experiment E-0011 ran on synthetic classification and retrieval prompts anchored on the gold answer, not on prose. On those prompts the registered pattern held at zero of two target budgets. That result is reported by the executor and has not passed audit. The prose version of C-0039 is still unmeasured. The candidates disagree on whether to kill (B) or keep testing (A), and the reviewers disagree on what should come first. I am fairly confident about what E-0011 measured, moderately confident about its synthetic numbers, and not confident about anything on prose.

All six focus claims are hypotheses (`kind: hypothesis`), not solutions. Both candidates note this. [OBS:knowledge/claims.jsonl]

---

## 1. Convergent (supported by both candidates; agreement is not evidence)

1. **What the projected energy is.** Let e be the compressed-minus-FP16 hidden state after final normalization. Let V be the matrix whose rows are output-head weight differences between the anchor token a and each of five competitors j. Then δ = Ve is exactly the vector of changes in those logit gaps. The projected energy C-0039 uses is ‖V⁺Ve‖² = δᵀ(VVᵀ)⁺δ: a squared logit-gap error weighted by the inverse Gram matrix of the competitor directions. With one competitor it becomes δ_j²/‖w_a − w_j‖², the squared distance moved perpendicular to that pairwise decision boundary. [INFER] (A used the pseudoinverse; B wrote an ordinary inverse. R1 notes that only the pseudoinverse covers linearly dependent competitor directions.)
2. **Significance is capped for any selector over the existing pool.** C-0003 records that even a benchmark oracle over the five knapsack-independent arms (`s0le`, `rjsd`, `sgap`, `genome`, `cpf`) finishes 1.01 and 0.92 macro points behind the knapsack at 5.155 and 5.762 GiB (gibibytes). Re-ranking that pool with projected error therefore cannot meet the charter goal. A useful metric would also need a new candidate generator. [OBS:knowledge/claims.jsonl C-0003] [INFER]
3. **No search metric has been established.** No result shows that projected error selects a better allocation. Explaining one historical pair, chosen after its benchmark ordering was known, is not evidence for a selector. [OBS:knowledge/claims.jsonl] [INFER]
4. **The children depend on the parent.** C-0057, C-0058, C-0059, C-0060 and C-0062 all assume, conditionally or explicitly, a prose reversal in which the knapsack has higher total but lower projected error. If that reversal is not established, they have nothing to explain. [OBS:knowledge/claims.jsonl]
5. **The archived prose top-two gap ordering for this exact pair matters.** A listed it as an unresolved lookup. B carried out the lookup (see §2, B-2). [OBS:candidates/A.md] [OBS:candidates/B.md]

## 2. Divergent (made by one candidate and kept after review)

### From B

**B-1. What E-0011 actually measured, and its result.**

*Design.* E-0011 used 201 synthetic base prompts across three generator seeds, each shown in 4 orders. Half are classification prompts (`cls`: in-context word-to-letter classification) and half are retrieval prompts (`kv`: retrieve a code word from 240 records). It took one decision position per prompt. The span links the **gold** answer token to FP16's five highest-scoring non-gold tokens. Energies are squared norms of the post-final-RMSNorm hidden-state error. The 95% intervals come from a paired bootstrap over base prompts. The known-answer fixtures passed: FP16 against itself gives zero, planted in-span noise gives a projected fraction of 1, and isotropic noise gives 0.00121 against an expected 5/4096. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/exec_report.md] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/summary.json] R1 independently read E-0011's registration and execution report and confirmed the synthetic, gold-anchored design. [OBS:reviews/R1.md]

*Registered outcome.* The registered pattern requires lower projected error **and** higher orthogonal error for the knapsack. It held at **0 of 2** target budgets.

*Total error.* This is a separate observation from the count. Pooled total error was **lower** for the knapsack at both targets, with paired 95% intervals excluding zero.

| Budget (GiB) | Projected error, knapsack − `s0le` (squared hidden-state units) [paired 95% interval] | Total error, knapsack − `s0le` [paired 95% interval] | Archived benchmark verdict, knapsack − `s0le` (macro points) |
|---|---|---|---|
| 4.548 (control) | +8.75 [+6.76, +10.74] | −966 [−1159, −773] | −1.31 |
| **5.155** | −5.29 [−7.49, −3.10] | −869 [−1396, −321] | +0.87 |
| 5.357 (control) | −5.26 [−6.32, −4.28] | −80 [−125, −39] | −0.74 |
| **5.762** | −0.33 [−0.74, +0.09] | −31 [−57, −4] | +1.06 |

[OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/summary.json]

*By family* (point estimates only; no intervals computed). Values are mean squared hidden-state error, knapsack / `s0le`:

| Family and budget | Total | Projected |
|---|---|---|
| Classification, 5.155 | 4840 / 2311 | 19.9 / 16.1 |
| Classification, 5.762 | 702 / 673 | 4.78 / 4.43 |
| Retrieval, 5.155 | 2759 / 7129 | 9.6 / 24.3 |
| Retrieval, 5.762 | 1218 / 1311 | 3.98 / 4.99 |

In the classification family, where FP16 accuracy is 0.955, the knapsack has the higher total error that C-0039 assumes. But its projected error is also higher at both targets. C-0039's falsifier is that projected error ranks the knapsack worse "at either target budget", so these are **adverse point estimates, pending paired intervals**. The pooled projected advantage at 5.155 GiB comes mostly from the retrieval family, where FP16 accuracy is only 0.144. On most retrieval prompts the gold-anchored span is therefore not FP16's own decision direction. [OBS:summary.json] [INFER] R2 adds that the pooled "lower total error" premise also rests on that retrieval family, which B itself flags as possibly malformed. [OBS:reviews/R2.md]

*Audit status.* B said the formal audit was still to be done. R1 reports that a first audit (`audit_codex.md`) already returned `pass: false`. That audit reproduced the primary aggregates from the per-prompt table and spot-checked total energy against raw states. It failed on missing run-provenance records and on incomplete verification of the external predictions used in the secondary shuffle-agreement analysis. R2 could not open the external files. Neither reviewer suspects the primary numbers were fabricated. [OBS:reviews/R1.md] [OBS:reviews/R2.md]

**B-2. Archived prose top-two gap error.** This is dm², the squared change in the gap between FP16's top-1 and top-2 logits, measured on the last 512 tokens of 16 `gov_report` documents. It is higher for the knapsack than for `s0le`: 3.758 vs 3.226 at 5.155 GiB (ratio 1.165) and 1.734 vs 1.506 at 5.762 GiB (ratio 1.152). It is also higher in every FP16-margin quartile at both budgets. For comparison, the knapsack's excess in TR (total centered-logit squared error) on the same documents is about 6% and 3%. [OBS:/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_H1q.jsonl] [OBS:context/PROJECT_recent.md] R1 confirmed these per-arm values.

Caveats: there is one quantized model per arm, no interval, and the documents are in-sample for `s0le`, which was selected by minimizing J on these same 16 documents. dm² is **not** C-0039's projected energy. Converting from one to the other divides each position's value by ‖w_a − w_j‖², which depends on the token pair, so the ordering after averaging can change even with a single competitor. Five competitors also add cross-terms. B's statement that the two are "proportional at rank 1" is withdrawn (see §4). [OBS:reviews/R1.md] [OBS:reviews/R2.md] [INFER]

**B-3. Closest existing work.**
- Task-based quantization in signal processing designs quantizers to minimize distortion of a task-relevant linear function of the signal, which is the same idea as projecting error onto a task subspace. [FACT:arXiv:1807.08305] [FACT:arXiv:2002.04290]
- *Greedy Decoding Is Not Precision-Invariant* relates cross-precision token flips to perturbations that exceed the top-1 versus top-k logit gap. R1 judges this closer than A's DeepFool precedent. [FACT:arXiv:2609.26621]
- Curvature-weighted mixed-precision allocation. [FACT:arXiv:1905.03696] [FACT:arXiv:1911.03852]
- Project graveyard: G-0087 (unweighted top-two squared gap error by margin quartile, descriptive, with the third quartile chosen post hoc from six splits); G-0001 (about 70 reweightings of fidelity scores, including margins, top-1 flips and confident-token restrictions); G-0047 to G-0049 (Bayes greedy-action regret, margin shift, margin crossing); G-0086 (margin erosion); G-0085 (TR). All are margin-family or fidelity readings that were closed or kept as descriptive only. [OBS:knowledge/graveyard.jsonl]

**B-4. A trivial baseline on the synthetic data.** On E-0011 at the two targets, total error alone orders the knapsack ahead of `s0le`, which matches the verdict sign without any projection. Across all four budgets, projected error matches the verdict sign at 4.548, 5.155 and 5.762 GiB (the last by point estimate only) but misses 5.357. Total error misses 4.548 and 5.357. This is a one-budget difference from one model per arm at one synthetic decision position, and it is not support for C-0039. [OBS:summary.json] [INFER]

**B-5. E-0018 donor coverage.** E-0018 is the registered competitor-substitution test. B predicts that donor coverage would be degenerate if E-0011's arrays were used. E-0011 stores one decision position per prompt order (shape [201, 4, 4096]), so the only "same-document" donors would be other orders of the same base prompt, which share the gold token and mostly share competitors. R1 classes this as an **unmeasured prediction** about a design different from the one registered. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0011_proj_v3.py] [OBS:reviews/R1.md]

**B-6. Notes for other threads.**
- T11 (E-0012 shuffle agreement) uses the same frozen manifest. FP16 accuracy on retrieval prompts is 0.144, against 0.207 for the knapsack and 0.056 for `s0le` at 5.155 GiB. Agreement on that family would mostly be agreement on wrong answers, and the prompts may be malformed for Qwen3. The cheapest check is to inspect five FP16 retrieval argmax tokens (0 GPU-hours).
- T09 (C-0041, compression corrects FP16 reference errors) gains a new benchmark-free instance: the knapsack beats FP16 on retrieval (0.207 vs 0.144).
- When projected error and shuffle agreement favor different arms, the projection-favored arm is correct more often. Because projected error here is a linearized gold margin, this is close to tautological. [OBS:summary.json] [INFER]

**B-7. Claims outside the focus.** B recommends parking C-0063 (slower key/value error accumulation with context), because one decision position per prompt cannot test it. B also suggests C-0061 (document sampling leaves prose orderings unresolved) is contradicted by E-0011's intervals. E-0011's intervals come from synthetic prompts, so the transfer objection R1 raised against the blanket kill applies here too. [OBS:summary.json] [OBS:reviews/R1.md]

### From A

**A-1. A sign counterexample.** Take one competitor with reference gap m > 0. Gap changes of +2m and −2m have the same projected energy, but only −2m flips the decision. A competitor outside the chosen five can also overtake the leader, and exact agreement with FP16 can preserve an FP16 error. So lower projected energy does not guarantee better decisions. A labeled this FATAL. R1 reclassifies it: it disproves a guarantee, but C-0039 only predicts an ordering for two fixed configurations and does not need that guarantee. [INFER] [OBS:reviews/R1.md]

**A-2. Leader reassignment leaves the span unchanged (C-0058).** Within a fixed set of six tokens, every pairwise difference is a linear combination of the differences from any chosen leader. So the span is identical whichever token leads. The registered same-leader donors therefore cannot identify a leading-token effect, even with unlimited data. The cheapest discriminating comparison uses same-leader and changed-leader donors on identical recipients, matched on rank, token overlap and measured span overlap. Equivalent retention under changed leaders, within a tolerance justified in advance, would defeat the pure leading-token account. [INFER] Both reviewers keep this point.

**A-3. C-0057 needs projector overlap reported.** Different competitor token sets can span nearly identical directions, which limits how sensitive any substitution test can be. Report projector overlap on eligible recipients. A resolved larger advantage under borrowed sets at either budget fails the two-budget prediction. If the interval classifications differ between budgets, report the outcome at each budget under the locked mixed-outcome rule: E-0018's decision row 8, which returns the narrower explanation to S3. [OBS:experiment/prereg.md] [INFER]

**A-4. A fixed plausible-token baseline for C-0059.** Negative contrasts under changed-leader donors could come from one recurring output-head subspace. A fixed plausible-token span is the cheap baseline. A resolved loss of the advantage under comparable changed-leader donors at either budget defeats cross-token sharing. Blaming the aggregate gap error on dilution across the vocabulary tail would also require measuring the tail's contribution. [INFER]

**A-5. An aggregation problem in C-0060.** The mean projected energy within a margin quartile is E[T·f], where T is total energy and f is the projected fraction. Equal mean fractions can hide different covariance between T and f. Use common bins defined from FP16, report each arm's energy-weighted fraction ΣTf/ΣT next to mean total energy, and fix an equivalence tolerance before reading arm contrasts. [INFER]

**A-6. Two separate exclusions for C-0062.** If each arm removes its own largest errors, the two arms are compared on different prefixes. So:
- Remove the highest-error 1% of positions using **one ranking shared by both arms**.
- Separately, remove the **eight largest FP16-magnitude channels** (a ranking defined from FP16).
- Report each exclusion on its own.

If the knapsack's excess total error stays positive at both budgets after each exclusion, the ledger falsifier is met. A reversal shows sensitivity to that exclusion but does not identify which compression operation produced the extremes. [OBS:knowledge/claims.jsonl] [INFER]

**A-7. Baselines and precedent for C-0039.** Compare projected energy against total error and against unweighted squared gap change on the same prefixes, to see whether the inverse-geometry weighting adds information. R2 notes that the unweighted squared gap is the quantity already tested in G-0087, so that comparison is a control, not a new metric. The closest precedent for the single-boundary geometry is DeepFool. [FACT:arXiv:1511.04599] The Tuned Lens is a related but different readout. [FACT:arXiv:2303.08112] [OBS:reviews/R2.md]

**A-8. What a selector claim would need.** Freeze the score before reading fresh outcomes. Compare it with J on the same independently generated pool under equal selection budgets. Evaluate its locked choice against the knapsack and the preset grid. [INFER]

## 3. Conflicts (not resolved here)

| # | Conflict | Cheapest resolving action and cost |
|---|---|---|
| 1 | **What E-0011 measured.** A describes E-0011 as the full-sample prose comparison with FP16-leader competitors and makes its audited result the next decision point. B says it measured synthetic gold-anchored prompts and no prose positions. | Read E-0011's registration and execution report: minutes, 0 GPU-hours. R1 reports having done this and found the synthetic design. A has not responded. |
| 2 | **Verdicts.** A: PROCEED with testing C-0039, PROCEED conditionally on C-0057, REVISE C-0058, C-0059, C-0060 and C-0062. B: KILL all six and cancel E-0018. | (a) Finish the S8 audit of E-0011, including provenance records and per-family paired intervals from `per_prompt.csv`: CPU minutes, 0 GPU-hours. (b) Inventory whether any archive holds aligned post-normalization prose states, FP16 token rankings and document identifiers: minutes. If none exists, the prose test needs a new probe; its cost is unmeasured, but E-0011 took 3.69 GPU-hours. |
| 3 | **Whether E-0018 can run.** A: proceed once input availability is verified. B: it cannot run as registered. | Check which arrays E-0011 stored and whether any store has many prose prefixes per document: minutes, 0 GPU-hours. |
| 4 | **Whether the prose dm² archive bears on C-0039.** B treats it as the rank-1 case of C-0039. A treats squared gap error as a complementary quantity. | Compute projected energy and dm² on the same prose prefixes. This needs the prose states from 2(b). |

The two reviewers also disagree about what comes first:
- **R1** rejected a blanket kill of the prose hypotheses **even if the synthetic audit succeeds**, because a synthetic, gold-anchored result and an unnormalized top-two prose proxy cannot stand in for the five-competitor prose projection. R1 named the prose-state inventory (2b) as the cheapest remaining prose check.
- **R2** could not inspect the external artifacts. It ranked the E-0011 audit with per-family intervals as the first action before any kill is recorded. It judged that the kills could then go through via the classification-family falsifier.

[OBS:reviews/R1.md] [OBS:reviews/R2.md]

## 4. Dropped

| Item | Source | Reason |
|---|---|---|
| Describing E-0011 as the full-sample prose comparison, and waiting for its prose result as the next decision | A | R1, fatal: E-0011's registration and execution report specify one gold-anchored position per synthetic prompt, so no audit can supply prose states. |
| "FATAL" label on the sign counterexample | A | R1: it disproves a guarantee that C-0039 does not need. The content is kept as A-1. |
| Blanket KILL of C-0057, C-0058, C-0059, C-0060 and C-0062 on the grounds that "the children have nothing to explain" | B | R1, fatal: it transfers a synthetic gold-answer result and an unnormalized top-two prose proxy to an unmeasured five-competitor prose projection. Higher gap error in confident quartiles also does not meet C-0060's falsifier, which is stated in total hidden-state error. |
| "Projected energy and dm² are proportional at rank 1" | B | R1 and R2: the divisor ‖w_a − w_j‖² depends on the token pair, so the summed quantities are not proportional. |
| Content attributed to arXiv:2608.26926 (top-1/top-2 gap tracking over the top 5 tokens) | B | R2 suspects misattribution: the paper exists, but its abstract describes a metric built from a signal-to-quantization-noise-ratio score plus a roofline latency model. The paper is removed from the refs. |
| Charter-exclusion arguments: C-0059's fixed plausible set as a "J variant", C-0062's trim as a "tail-mean variant", and "hand-tuned constants: FATAL" | B | R2: those exclusions cover new search metrics, and these are diagnostic hypotheses. Unset cut-offs are a design weakness, not a charter violation. |
| "The formal audit remains to be done" | B | R1: a first audit already returned `pass: false` (see B-1). |
| Ordinary matrix inverse (VVᵀ)⁻¹ | B | R1: it assumes independent competitor directions. The pseudoinverse form is kept. |

## 5. Ranked shortlist (for this stage)

1. **Finish the S8 audit of E-0011**, adding provenance records and per-family paired 95% intervals: 0 GPU-hours, CPU minutes. It settles the synthetic test, including whether the classification-family adverse point estimates are resolved.
2. **Inventory stored prose states**: aligned post-normalization prose states for both arms, FP16 token rankings, and document identifiers. This takes minutes. It decides whether C-0039's prose prediction and the children can be tested at all, and it is the check R1 named.
3. **Hold E-0018 (competitor substitution) and recommend cancelling it at the next S8.** The present reason it cannot run as registered is that it needs prose prefixes grouped by document, and E-0011 did not store them (per R1's reading of E-0011's registration and report). Its first two decision rows depend on an audited parent verdict that is not yet available. [OBS:experiment/prereg.md] [OBS:reviews/R1.md]
4. **If no prose states exist, run one minimal prose projection probe.** It would compute total error, five-competitor projected error, unweighted dm² (the G-0087 control), energy-weighted fractions by quartile (A-5), and the two separate exclusions (A-6) in a single pass. Cost is unmeasured. Only C-0039 depends on it directly; the children become relevant only if the reversal appears.
5. **Park C-0063** (slower key/value error accumulation with context). Neither existing dataset can test it.

Hypothesis priority: C-0039 matters most, because every child depends on it. C-0060 and C-0062 come next, since they are cheap to measure in the same prose pass. C-0057, C-0058 and C-0059 matter only if the reversal is established, and C-0058 additionally needs changed-leader donors (A-2).

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0064","kind":"observation","title":"Synthetic E-0011 projection test is adverse","statement":"In E-0011 on Qwen3-8B, which used 201 synthetic base prompts in 4 orders (half in-context word-to-letter classification, half code-word retrieval from 240 records) with one gold-anchored decision position each, the knapsack showed the registered pattern of lower projected and higher orthogonal post-normalization hidden-state error than s0le (the allocation selected by searching to minimize the original average next-token divergence from FP16 on prose) at zero of two target budgets. Its knapsack-minus-s0le differences in squared hidden-state units, with paired 95% bootstrap intervals over base prompts, were -5.29 [-7.49, -3.10] projected and -869 [-1396, -321] total at 5.155 GiB, and -0.33 [-0.74, +0.09] projected and -31 [-57, -4] total at 5.762 GiB, so pooled total error was lower for the knapsack. In the classification family alone, point estimates without intervals had the knapsack higher on both total and projected error at both target budgets. These figures are from the executor report; a first audit reproduced the primary aggregates but returned pass false because run-provenance records were missing.","status":"observed","evidence":[{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/exec_report.md"},{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/audit_codex.md"}],"parents":["C-0039"],"predictions":[],"falsified_by":"","source":"B"}
{"op":"add","id":"C-0065","kind":"observation","title":"Archived prose top-two gap error favors s0le","statement":"On the last 512 tokens of 16 gov_report documents, the archived squared change in the FP16 top-1 minus top-2 logit gap was higher for the Qwen3-8B knapsack than for s0le (the allocation selected by searching to minimize the original average next-token divergence from FP16 on these same documents): 3.758 versus 3.226 at 5.155 GiB and 1.734 versus 1.506 at 5.762 GiB, and higher in every FP16-margin quartile at both budgets. These are single-model values without intervals, in-sample for s0le, and they are not C-0039's projected hidden-state energy, because the conversion divides by a token-pair-dependent squared output-weight-difference norm.","status":"observed","evidence":[{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_H1q.jsonl"}],"parents":["C-0039"],"predictions":[],"falsified_by":"","source":"B"}
{"op":"update","id":"C-0039","status":"hypothesized","notes":"Iteration 34 (S5): E-0011 tested only synthetic gold-anchored classification and retrieval prompts. The registered pattern held at zero of two target budgets there, and classification-family point estimates are adverse pending paired intervals (see C-0064). The prose prediction has not been measured; the archived prose top-two gap error (C-0065) is a different quantity. One candidate voted KILL and the other PROCEED. One reviewer rejected killing the prose hypotheses on synthetic evidence and recommended an inventory of stored prose states; the other reviewer could not inspect the artifacts and put completion of the E-0011 audit first."}
{"op":"update","id":"C-0057","status":"hypothesized","notes":"Iteration 34 (S5): its test E-0018 cannot run as registered, because it needs prose prefixes grouped by document and E-0011 stored one synthetic decision position per prompt order. Any future test should report projector overlap between own and donor competitor spans, and the outcome at each budget when the two budgets disagree."}
{"op":"update","id":"C-0058","status":"hypothesized","notes":"Iteration 34 (S5): reassigning the leader within a fixed six-token set leaves the span of pairwise output-weight differences unchanged, so same-leader donors cannot identify a leading-token effect. Testing requires same-leader and changed-leader donors on identical recipients, matched on rank, token overlap and span overlap, with an equivalence tolerance fixed in advance. Depends on a prose reversal that has not been measured."}
{"op":"update","id":"C-0059","status":"hypothesized","notes":"Iteration 34 (S5): a fixed plausible-token span is the cheap specificity baseline, and attributing aggregate gap error to vocabulary-tail dilution requires measuring the tail contribution. Depends on a prose reversal that has not been measured."}
{"op":"update","id":"C-0060","status":"hypothesized","notes":"Iteration 34 (S5): mean projected energy within a quartile equals the mean of total energy times projected fraction, so analyses must use common FP16-defined bins, report the energy-weighted projected fraction alongside mean total energy, and fix an equivalence tolerance before reading arm contrasts. Archived prose gap error is higher for the knapsack in confident quartiles, but that is gap error, not the total hidden-state error the falsifier names."}
{"op":"update","id":"C-0062","status":"hypothesized","notes":"Iteration 34 (S5): the position trim must use one error ranking shared by both arms (removing the highest-error 1 percent of positions), and removing the eight largest FP16-magnitude channels must be reported separately. On synthetic E-0011 prompts the knapsack's pooled total error was lower, but its classification-family total error was higher; the prose premise has not been measured."}
```

```refs-jsonl
{"id":"arXiv:1511.04599","title":"DeepFool: a simple and accurate method to fool deep neural networks"}
{"id":"arXiv:2303.08112","title":"Eliciting Latent Predictions from Transformers with the Tuned Lens"}
{"id":"arXiv:1807.08305","title":"Hardware-Limited Task-Based Quantization"}
{"id":"arXiv:2002.04290","title":"Task-Based Quantization with Application to MIMO Receivers"}
{"id":"arXiv:1905.03696","title":"HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision"}
{"id":"arXiv:1911.03852","title":"HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks"}
{"id":"arXiv:2609.26621","title":"Greedy Decoding Is Not Precision-Invariant: Cross-Precision Output Divergence in LLM Inference"}
```

```matrix-csv
arXiv:1511.04599,"DeepFool: a simple and accurate method to fool deep neural networks","image classifiers, adversarial perturbation","locally affine class-score boundaries","minimal perturbation is distance to nearest boundary along score-difference normals","method + experiments","nonlinear boundaries; many near competitors","precedent for single-competitor projected-energy geometry in C-0039"
arXiv:1807.08305,"Hardware-Limited Task-Based Quantization","signal processing, quantizer design","linear task function of the signal","minimize distortion of the task projection, not of the signal","theory + simulation","nonlinear tasks","same principle as error projected onto an answer-discriminating subspace"
arXiv:2609.26621,"Greedy Decoding Is Not Precision-Invariant: Cross-Precision Output Divergence in LLM Inference","LLM inference across numeric precisions","token flips require perturbation exceeding top-1 versus top-k logit gap","top-two logit margin governs cross-precision divergence","experiments","not tested on mixed-precision allocation choice","closest LLM work relating directional perturbation and top-two margin"
```

No graveyard entries: neither review supported a kill on the present evidence, so the kill conflict stays open (§3, row 2).

~~~brief
**What changed.** The parent experiment E-0011 turned out to have tested synthetic classification and retrieval prompts, not prose. There, the predicted pattern held at zero of two memory budgets. The prose version of the hypothesis is still unmeasured.
**Question.** Should we drop C-0039 and its five children? C-0039 says the knapsack allocation has more total hidden-state error than s0le (the allocation chosen by searching on the original divergence score) but less error along directions separating the answer from its five closest competing tokens, at 5.155 and 5.762 gibibytes (GiB). The children say which competitors are protected (C-0057, C-0058, C-0059), whether confidence strata explain it (C-0060), and whether extreme positions or channels do (C-0062).
**Result.** The registered pattern (lower projected error and higher orthogonal error for the knapsack) held at zero of two target budgets. Separately, the knapsack's total error was lower at both. In the classification half alone, the knapsack's projected error was higher at both budgets. That is an adverse point estimate, pending paired intervals. Older prose archives show a larger squared change in the gap between the top two token scores for the knapsack. That is a different quantity from projected error.
**Why we think so.** An unaudited executor report. A first audit reproduced the main numbers but failed on missing run records. The prose gap values come from one model per allocation, with no intervals.
**What would prove it wrong.** On prose, higher projected error for the knapsack at either target budget, or projected error ranking the arms the same way as total error.
**Disagreements.** One model voted to drop all six, the other to keep testing. One reviewer rejected dropping the prose hypotheses on synthetic evidence and urged checking whether prose states are stored. The other could not inspect the files and put the audit first.
**Next.** Finish the audit (no GPU, CPU minutes) and check whether prose states are stored (minutes). The competitor-substitution experiment E-0018 cannot run as registered because its prose inputs are missing.
~~~