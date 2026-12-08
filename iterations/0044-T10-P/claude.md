# T10, iteration 44 (Stage P): the full-sample prose test of C-0039 replaces the infeasible E-0018

**Summary.** C-0039 is the hypothesis that the knapsack's quantization error is smaller than `s0le`'s along the hidden-state directions that separate the model's likely next tokens. E-0018 was meant to test it but could not run: it needed prose hidden states stored per document, and only synthetic states from E-0011 exist. The three targets C-0057, C-0058 and C-0059 each explain *where* that protection comes from. All three depend on a prose result that has never been measured, so testing them now would pile mechanism probes on an unmeasured effect. I therefore propose killing them, parking the other four conditional children (C-0060 to C-0063), and running the test that C-0039 itself depends on. The design compares this decision-subspace score against two rivals, J and total error, on prose at all four verdict budgets, with a kill row fixed in advance. It also tests two cheaper "boring" explanations of any result. My prior that C-0039 survives is low, about 15%, because archived prose logit-gap error already favours `s0le` (C-0065). The test costs about 5 GPU-hours and decides the thread either way.

## Analysis

### Why the three targets are not tested now
- **The parent effect is unmeasured on prose.**
  - C-0057 (each prefix's own competitors get extra protection), C-0058 (protection follows the leading token) and C-0059 (protection extends to shared plausible tokens) are each stated "conditional on" or "the knapsack's hypothesized advantage". That advantage is C-0039's prose reversal. [OBS:knowledge/claims.jsonl]
  - E-0018 (the own-competitor versus borrowed-competitor test for C-0057) found 0 eligible prose documents. It found 0 because the only stored hidden states are E-0011's synthetic prompts, with one decision position per prompt order. [OBS:experiment/exec_report.md]
- **The PI asked for no more variants.** The directive of 2026-12-03 06:45 says that after E-0011 the threads should "propose the next theory-derived metric/method candidates rather than variants of these two". C-0057 to C-0059 are variants of C-0039. [OBS:process/directives.md]
- **The thread limit forces it.** This thread holds eight hypothesized claims with no experiment of their own (C-0039 and C-0057 to C-0063). The rule allows at most three.

### Prior evidence on C-0039 itself
- **Against, on prose:** the archived squared change in the FP16 top-1 minus top-2 logit gap is higher for the knapsack than for `s0le`, in every FP16-margin quartile at both target budgets: 3.758 vs 3.226 at 5.155 GiB, and 1.734 vs 1.506 at 5.762 GiB (C-0065). [OBS:knowledge/claims.jsonl C-0065]
  - Gap error equals (v₁₂·e)², where e is the hidden-state error and v₁₂ = w₁ − w₂ is the difference of the two output-weight rows. It is therefore the logit-scale energy of e along one competitor direction. [INFER]
  - Total centred-logit error (TR) also ranks the knapsack below `s0le` at both targets (C-0002). [OBS:knowledge/claims.jsonl C-0002]
  - So the full-vocabulary logit error and the top-2 logit error both favour `s0le`. [INFER]
- **What is left for C-0039:** the *normalized* hidden-space projection P = V†V onto the five answer-minus-competitor directions. That projection removes the norms of the output-weight differences. If the hidden-space projection favours the knapsack while logit-space error does not, the result does not bear on decisions, because greedy and argmax decisions act on logits. [INFER]
- **Synthetic evidence (E-0011):** the registered pattern held at 0 of 2 target budgets. Total error was *lower* for the knapsack (−869 [−1396, −321] at 5.155 GiB) (C-0064). That is synthetic data, not prose. [OBS:knowledge/claims.jsonl C-0064]

### Nearest previous attempts
| Earlier attempt | How it relates to this test |
|---|---|
| G-0085 (TR, total centred-logit squared error): concordance .722 vs J .561 on the 40-configuration panel; missed the no-harm gate at 5.357 GiB | The logit-scale competitor energy L defined below is TR restricted to the five competitors of each position's own FP16 answer. It is reported as a control, not proposed as a metric. |
| G-0084 (spectral S, a repeated error direction) | Used a direction shared across positions, not one specific to each position. |
| G-0049 (margin crossing, Bayes risk) and G-0044 (decision-state readings) | Scalar margin readings, not subspace energy. |
| G-0133 and G-0134 (optimizer's and winner's curse on held-out documents) | `s0le` kept the lowest J on held-out documents (9 of 10 budgets). That justifies held-out documents as the primary set without reviving the overfitting hypothesis. |

The revival condition for these graveyard rows is "a new mechanism with a prediction that differs from the row". That condition is met only by C-0039's distinct prediction: the *own-competitor projection* reverses the ordering that TR and gap error give. If the projection simply agrees with TR, C-0039 is a TR variant and dies.

### Literature (searched this session)
No paper found projects quantization error onto the span of each position's own answer-minus-competitor unembedding differences as an allocation metric. The closest work:
- LFQ (arXiv:2605.29756) uses a cross-entropy objective on final-block logits. That is a divergence objective of the excluded J family.
- Beyond Outliers (arXiv:2603.17354) projects layer output singular vectors onto the unembedding matrix. Its score is data-free and static, not built from the error at each position.
- RSAVQ (arXiv:2510.01240) projects error onto natural-gradient directions of the loss, not onto competitor directions.

None of these settles our question. [FACT:arXiv:2605.29756] [FACT:arXiv:2603.17354] [FACT:arXiv:2510.01240]

### Competing hypotheses for the prose outcome
The metrics used below:
- **T**: total hidden-state error energy, ‖e‖².
- **A**: own-competitor projected energy, ‖Pe‖², in the hidden space (C-0039's quantity).
- **L**: logit-scale competitor energy, ‖Ve‖², where V holds the five answer-minus-competitor output-weight rows.
- **J**: the J-search objective (average divergence from FP16 on prose).

| # | Hypothesis | Mechanism | Unique prediction | Falsifier | Prior |
|---|---|---|---|---|---|
| H1 = C-0039 | Decision-subspace protection | Knapsack error is larger overall but avoids the answer-discriminating directions. | A favours the knapsack at 5.155 and 5.762 GiB while T favours `s0le`, *and* A favours `s0le` at 4.548 and 5.357 GiB. | A favours `s0le` at either target. | Low, about 15%: C-0065 and C-0002 point the other way. [INFER] |
| H2 = C-0071 (boring) | Projection is just a share of total error | ‖Pe‖² ≈ (r/d)·‖e‖², plus noise. The span adds no information. | The sign of A matches the sign of T at all four budgets, so A inherits J's two wrong signs. | A and T have resolved opposite signs at any budget. | High, about 55%. [INFER] |
| H3 = C-0072 (artifact) | The reversal comes from normalization | P removes the norms of the output-weight differences. The knapsack's error falls on directions with small output-weight norms, where logit changes are small. | A favours the knapsack but L favours `s0le` at a target budget. | A and L agree in sign at both targets. | About 20%, possible given C-0065. [INFER] |
| H4 (folded into C-0061) | Document noise | With 16 documents the paired differences cannot be resolved. | Every document-bootstrap interval for A and T contains 0. | Any interval excludes 0. | About 10%. [SPEC] |

### Discrimination table
Rows are hypotheses; columns are candidate measurements. "k<s" means the knapsack has the smaller value.

| Hypothesis | Sign of A at both targets | Sign of A vs sign of T | Sign of A vs sign of L | Own vs borrowed competitors (C-0057) |
|---|---|---|---|---|
| H1 | k<s | opposite | same | uninformative until H1 holds |
| H2 | k>s | same | same | uninformative |
| H3 | k<s | opposite | **opposite** | uninformative |
| H4 | interval contains 0 | — | — | — |

**The highest-value measurement per GPU-hour** is one prose pass that saves the error e, the FP16 top-6 token ids and the output-weight rows for each arm. It yields A, T, L and J together, which separates H1, H2, H3 and H4 in one run. The same stored states also make every killed or parked child (C-0057 to C-0063) testable later at zero GPU cost.

## Open questions
- **Do H1 and C-0065 contradict each other?** Not exactly: C-0065 is the error for one competitor pair at logit scale, while H1 uses five competitors at hidden scale. The run itself settles it (L against A).
- **Does an L-based metric deserve a separate claim?** If L favours the knapsack at both targets while TR does not, the "competitor-restricted TR" would be a new candidate. Without that result it would be a TR variant, which is in the graveyard. Decide at A, not now.

## Ranked shortlist
1. **E-new**: the prose decision-subspace test of C-0039 against J and T, separating C-0071 and C-0072. About 5 GPU-hours, and it decides the thread.
2. The own-versus-borrowed contrast (formerly E-0018) on the same stored states. Run only if H1 survives, at 0 GPU.
3. Everything else is parked.

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0071","kind":"hypothesis","title":"Competitor projection merely tracks total error","statement":"On Qwen3-8B prose (gov_report, last 512 tokens), the knapsack-minus-s0le difference in hidden-state error energy projected onto each position's own five answer-minus-competitor unembedding directions has the same sign as the difference in total hidden-state error energy at each of 4.548, 5.155, 5.357 and 5.762 GiB, so the projection carries no ranking information beyond total error.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["Projected-energy and total-energy knapsack-minus-s0le point estimates share sign at all four budgets on 16 held-out gov_report documents."],"falsified_by":"At any of the four budgets the paired document-bootstrap 95% intervals for projected and total energy differences both exclude zero with opposite signs.","source":"A"}
{"op":"add","id":"C-0072","kind":"hypothesis","title":"Hidden-space projection reversal is a normalization artifact","statement":"If the knapsack shows lower own-competitor projected hidden-state error energy than s0le on Qwen3-8B prose at a target budget (5.155 or 5.762 GiB), the same comparison measured in logit units (squared change of the five answer-minus-competitor logit differences) favours s0le, because the orthogonal projector discards the norms of the unembedding differences.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["At a target budget where the hidden-space projected difference is negative, the logit-scale competitor energy difference is positive."],"falsified_by":"At both target budgets the hidden-space projected and logit-scale competitor energy differences have the same sign.","source":"A"}
{"op":"update","id":"C-0039","status":"hypothesized","notes":"Iteration 44 (P): E-0018 was infeasible (no prose states archived). Children C-0057-C-0059 proposed for kill and C-0060-C-0063 for parking; replaced by one full-sample prose test against J and total error at four budgets, with logit-scale competitor energy as the normalization-artifact control (C-0072) and total-error equivalence as the boring rival (C-0071). Prior is low because archived prose top-two gap error (C-0065) and total centred-logit error (C-0002) favour s0le."}
{"op":"update","id":"C-0060","status":"parked","notes":"Parked iteration 44: conditional on a prose projected-energy reversal that has not been measured; the stored states of the prose test make it testable at zero GPU if C-0039 survives."}
{"op":"update","id":"C-0061","status":"parked","notes":"Parked iteration 44: its prediction (all document intervals contain zero) is reported as a by-product of the C-0039 prose test and needs no separate experiment."}
{"op":"update","id":"C-0062","status":"parked","notes":"Parked iteration 44: conditional on a positive knapsack total-error excess on prose, which the C-0039 prose test measures; trims can be applied to the stored states at zero GPU."}
{"op":"update","id":"C-0063","status":"parked","notes":"Parked iteration 44: position profile of total error is computable from the C-0039 prose test's stored states at zero GPU if the parent survives."}
```

```graveyard-jsonl
{"claim_ids":["C-0057"],"summary":"Hypothesis that the knapsack's projected-error advantage over s0le on Qwen3-8B prose is larger when each prefix is scored with its own top-5 competitors than with competitors borrowed from a matched same-document donor prefix.","reason":"Its test E-0018 was infeasible because no prose hidden states were archived, its premise (a prose projected-energy reversal favouring the knapsack) has never been measured, and the PI directed that variants of C-0039 not be pursued before the parent result.","revive_if":"The C-0039 prose test shows lower knapsack own-competitor projected energy than s0le with document-bootstrap intervals below zero at both 5.155 and 5.762 GiB, and the logit-scale competitor energy agrees in sign."}
{"claim_ids":["C-0058"],"summary":"Hypothesis that the knapsack's projected-error advantage over s0le on Qwen3-8B prose is shared among prefixes with the same FP16 leading token and weakens when that token changes.","reason":"Conditional on an unmeasured prose reversal, and same-leader donors cannot identify a leading-token effect because reassigning the leader within a fixed six-token set leaves the span of pairwise output-weight differences unchanged.","revive_if":"The C-0039 prose reversal is established at both target budgets and a design with rank-, overlap- and coverage-matched changed-leader donors and a preset equivalence tolerance is available."}
{"claim_ids":["C-0059"],"summary":"Hypothesis that the knapsack's projected-error advantage over s0le on Qwen3-8B prose extends to plausible-token spans shared across leading-token identities.","reason":"Conditional on an unmeasured prose reversal; a variant of C-0039 that the PI directed not to pursue before the parent result.","revive_if":"The C-0039 prose reversal is established at both target budgets with resolved intervals, and the logit-scale competitor energy agrees in sign."}
```

```refs-jsonl
{"id":"arXiv:2605.29756","title":"LFQ: Logit-aware Final-block Quantization for Boosting the Generation Quality of Low-Bit Quantized LLMs"}
{"id":"arXiv:2603.17354","title":"Beyond Outliers: A Data-Free Layer-wise Mixed-Precision Quantization Approach Driven by Numerical and Structural Dual-Sensitivity"}
{"id":"arXiv:2510.01240","title":"RSAVQ: Riemannian Sensitivity-Aware Vector Quantization for Large Language Models"}
```

```searches-jsonl
{"query":"quantization error projected onto unembedding logit-difference directions top competitors language model sensitivity metric","where":"web","purpose":"novelty of C-0039 decision-subspace error metric","found":[{"id":"arXiv:2605.29756","title":"LFQ: Logit-aware Final-block Quantization for Boosting the Generation Quality of Low-Bit Quantized LLMs","relevance":"partial","note":"Final-block quantization with a cross-entropy objective on logits; a divergence objective, not a competitor-subspace projection."},{"id":"arXiv:2510.01240","title":"RSAVQ: Riemannian Sensitivity-Aware Vector Quantization for Large Language Models","relevance":"partial","note":"Projects error onto natural-gradient directions of the loss, not onto unembedding competitor differences."}],"conclusion":"No work found that scores allocations by error energy in the span of each position's own answer-minus-competitor unembedding differences."}
{"query":"arXiv mixed-precision quantization LLM output-aware sensitivity final hidden state error lm_head subspace","where":"web","purpose":"closest prior work and alternative terminology for C-0039","found":[{"id":"arXiv:2603.17354","title":"Beyond Outliers: A Data-Free Layer-wise Mixed-Precision Quantization Approach Driven by Numerical and Structural Dual-Sensitivity","relevance":"partial","note":"Data-free layer sensitivity that projects output singular vectors onto the unembedding matrix; static, not per-position error, no competitor set."}],"conclusion":"Unembedding-aware sensitivity exists only in static data-free form; no position-specific competitor-span error metric found."}
```

```matrix-csv
arXiv:2605.29756,"LFQ: Logit-aware Final-block Quantization for Boosting the Generation Quality of Low-Bit Quantized LLMs","LLM weight quantization","final block dominates logit error","logit cross-entropy objective for final block","method paper","divergence objective (J family)","closest logit-level objective; excluded as J-family, not a subspace metric"
arXiv:2603.17354,"Beyond Outliers: A Data-Free Layer-wise Mixed-Precision Quantization Approach Driven by Numerical and Structural Dual-Sensitivity","layer-wise mixed precision","data-free sensitivity suffices","output singular vectors projected onto unembedding","method paper","no per-position or competitor information","nearest static analogue of C-0039"
arXiv:2510.01240,"RSAVQ: Riemannian Sensitivity-Aware Vector Quantization for Large Language Models","vector quantization of LLMs","Fisher geometry captures sensitivity","error projected onto low-sensitivity natural-gradient directions","method paper","loss-gradient directions, not decision directions","alternative direction choice for error projection"
```

```concept
flowchart LR
  D[16 held-out gov_report docs] --> F[FP16 Qwen3-8B]
  D --> K[knapsack config]
  D --> S["s0le config"]
  F --> E["error e = h_arm - h_FP16 (final norm)"]
  K --> E
  S --> E
  F --> V["own top-5 competitor directions V (changed: per position)"]
  E --> A["A = projected energy |Pe|^2"]
  E --> T["T = total |e|^2"]
  E --> L["L = logit-scale |Ve|^2"]
  V --> A
  V --> L
```

~~~prereg
# Preregistration — Does decision-subspace error rank the knapsack correctly on prose?

**In plain words.** We measure how much each compressed model's final hidden state moves away from the 16-bit model on prose. We then ask whether the part of that movement lying along the directions that separate the model's own likely next tokens ranks the knapsack and `s0le` (the J-search pick) the way the benchmark does, at all four budgets where the benchmark has a resolved or near-resolved winner. J, the existing divergence metric, gets the two target budgets wrong. This score must get them right without breaking the other two. [INFER]

- Type: discriminative test of a metric against measured rivals
- Target claims: C-0039 (decision-subspace protection), C-0071 (projection only tracks total error), C-0072 (hidden-space reversal is a normalization artifact)
- Code change: new. A small new probe under `tests/rloop/`, reusing E-0011's model loader and head-input capture and the J pipeline's gov_report document loader. It saves final-norm states on prose instead of synthetic prompts.
- Depends on: none

## Hypotheses under test & predictions
| Hypothesis | A (knapsack − s0le) at 5.155 / 5.762 GiB | A at 4.548 / 5.357 GiB | Sign of A vs T | Sign of A vs L |
|---|---|---|---|---|
| C-0039 (H1) | < 0 at both, interval below 0 | > 0 at both | opposite at the targets | same |
| C-0071 (H2) | > 0, same sign as T | same sign as T | same at all 4 budgets | same |
| C-0072 (H3) | < 0 | — | opposite | **opposite** (L > 0) |
| Noise (C-0061) | interval contains 0 | interval contains 0 | — | — |

The benchmark signs to match (C-0001, knapsack minus `s0le`, 8-family macro):
- 4.548 GiB: −1.31, knapsack loses (interval just reaches +0.04)
- 5.155 GiB: +0.87, knapsack wins
- 5.357 GiB: −0.74, knapsack loses
- 5.762 GiB: +1.06, knapsack wins

A metric ranks correctly when the knapsack has *lower* error exactly where it wins.

```predictions
- claim: C-0039
  metric: proj_diff_ci_upper_5_155_gib
  group: knapsack_minus_s0le
  vs: s0le
  role: win
  direction: below
  threshold: 0
  why: "Upper 95% document-bootstrap bound of knapsack-minus-s0le own-competitor projected energy below zero at 5.155 GiB, where the knapsack wins the verdict and J ranks it worse."
- claim: C-0039
  metric: proj_diff_ci_upper_5_762_gib
  group: knapsack_minus_s0le
  vs: s0le
  role: win
  direction: below
  threshold: 0
  why: "Same at 5.762 GiB."
- claim: C-0039
  metric: proj_diff_5_155_gib
  group: knapsack_minus_s0le
  vs: s0le
  role: kill
  direction: above
  threshold: 0
  why: "A non-negative point estimate at 5.155 GiB means the projected score ranks the knapsack no better than s0le, repeating J's error."
- claim: C-0039
  metric: proj_diff_5_762_gib
  group: knapsack_minus_s0le
  vs: s0le
  role: kill
  direction: above
  threshold: 0
  why: "Same at 5.762 GiB."
- claim: C-0072
  metric: logit_comp_diff_5_155_gib
  group: knapsack_minus_s0le
  vs: s0le
  role: win
  direction: above
  threshold: 0
  why: "If hidden-space projected energy favours the knapsack but logit-scale competitor energy favours s0le, the reversal is a normalization artifact."
```

## Design
- **Manipulated variable:** the allocation, at four budgets (4.548, 5.155, 5.357, 5.762 GiB) × 2 arms (the archived knapsack and `s0le` configurations from their `archs.csv`), plus one FP16 reference run. That makes 9 model passes. The knapsack is used unchanged as a comparator only.
- **Fixed across arms:**
  - the documents, context length and scored positions;
  - the AWQ quantization recipe and calibration draw as archived;
  - KV-cache quantization and ThinK pruning exactly as in the J pipeline;
  - GPU type (L40S) and greedy-free teacher forcing.
- **Items:**
  - **Primary:** 16 gov_report documents disjoint from J's 16 selection documents, so that `s0le`'s in-sample advantage cannot drive the result (the same disjoint set as G-0133 if recorded, otherwise the next 16 by index; log the ids).
  - **Secondary:** J's own 16 selection documents.
  - On each document, score the last 512 positions under J's context length. That gives 8,192 positions per arm per set.
- **Saved per position:** the post-final-norm state h (float16), the FP16 top-6 token ids, the document id and the position. Also save the output-weight rows for all distinct ids. These states make C-0057 to C-0063 testable later at 0 GPU-hours.
- **Metrics, all computed per position and then averaged over positions within a document and then over documents with equal weight:**
  - e = h_arm − h_FP16 (the hidden-state error);
  - V = the 5 rows w_top1 − w_topk, for k = 2 to 6;
  - P = V†V, the orthogonal projector onto the span of V, in float64 with a rank cutoff of max(dim)·eps·σ_max;
  - **A** = ‖Pe‖² (C-0039's quantity);
  - **T** = ‖e‖²;
  - **L** = ‖Ve‖² (squared change of the five logit differences);
  - **J** recomputed on the same positions, as the rival readout and for the sanity check;
  - **TR**, the total centred-logit error, as a descriptive control only.
- **Noise and sizing:**
  - **The decision:** kill C-0039 or keep it as a candidate for a prospective trial.
  - **The smallest effect that matters:** a sign. Any resolved knapsack advantage at both targets would separate the score from J.
  - **Expected noise:** the fixed models leave only document-sampling variance. C-0065 shows arm differences of about 14% of the level on the top-2 gap, which 16 documents can plausibly resolve. If they cannot, C-0061 (the noise explanation) takes the outcome, which is itself informative. No extra seeds are needed; the bootstrap uses seed 11 with 10,000 replicates.
- **Statistics:** paired document bootstrap. Resample whole documents jointly across arms and budgets. Use percentile 95% intervals; no multiplicity correction is applied to the primary pair, because the win requires *both* targets.

## Strongest simple baselines (rivals)
- **J**, which is what selected `s0le`. Archived result: it ranks the knapsack worse at both targets, so 2 of 4 signs are correct.
- **T**, total error at the same positions. It is the trivial explanation: if A just tracks T, the projection adds nothing (C-0071).
- Both rivals come from the same pass, so compute and tuning are matched exactly.

## Known-answer sanity tests (all must pass before results are read)
1. FP16 compared with itself gives A = T = L = 0.
2. Isotropic Gaussian e in 4096 dimensions gives a mean A/T within 3 Monte Carlo standard errors of r/d, with r = 5 (seeds 11, 23, 47). An e inside the span gives A/T = 1.
3. The recomputed J for `s0le` and for the knapsack at 5.155 GiB on the selection documents matches the archived J within 2% relative. If it does not, the pipeline differs from the archive and the outcome is I (inconclusive).
4. Smoke test on one document and one arm before submitting the full run.

## Primary diagnostic metric
The knapsack-minus-`s0le` difference in A on the held-out documents, at 5.155 and 5.762 GiB.

## Decision rule
Apply the first row that matches.

| Outcome | Interpretation | Claim status change | Next |
|---|---|---|---|
| Any sanity test fails | The pipeline is not trustworthy | none (I) | D, redesign |
| A ≥ 0 (point estimate) at 5.155 or 5.762 GiB | The score repeats J's error at a target | C-0039 refuted. C-0071 supported if A's sign matches T at all 4 budgets. | A, then the graveyard; the thread STOPs |
| A's interval is below 0 at both targets and L > 0 at a target | A hidden-space-only reversal, not a decision-relevant one | C-0072 supported; C-0039 refuted as a decision metric | A, then STOP |
| A's interval is below 0 at both targets, L agrees in sign, and A > 0 at both 4.548 and 5.357 GiB | All 4 signs match the benchmark, where J matches 2 | C-0039 supported on the panel (reject-only panel, so adoption is not established) | P: design a prospective uniform-pool trial with E-0013's pool, plus the 0-GPU C-0057 contrast |
| Same as the row above, but A < 0 at 4.548 or 5.357 GiB | The score favours the knapsack everywhere: a bias, not a ranking | C-0039 refuted (no-harm failure, as for TR) | A, then STOP |
| A < 0 at both targets with an interval containing 0 at either | Unresolved at this size | hold; C-0061 noted | A: decide whether to extend to 32 documents (about 2.5 GPU-hours) |

## Budget
- **GPU-hours:** estimate 5 on L40S (9 passes × 32 documents, about 0.5 GPU-hour per pass including the quantized model load); hard cap 8.
- **CPU analysis:** under 2 hours on cpu-max10.
- **Storage:** about 0.6 GB of float16 states per set.

## Pseudocode
```
smoke: one doc, FP16 + s0le@5.155 -> check shapes, J vs archive
for arm in [fp16] + [knap, s0le] x [4.548, 5.155, 5.357, 5.762]:
    load arm exactly as J pipeline (AWQ W, KV quant, ThinK)
    with torch.no_grad():
        for doc in heldout16 + select16:
            h = final_norm_states(doc)[-512:]
            save h (fp16), doc id, positions; if fp16: save top6 ids
compute J per arm per doc (check vs archive)
for each position: e, V, P (float64), A, T, L, TR
aggregate: positions -> doc -> mean over docs
paired document bootstrap (10k, seed 11) for knap - s0le per budget
run fixtures; write metrics.json with the predictions keys; apply decision table
```
~~~

## Brief

~~~brief
**What changed.** This thread's previous test could not run because no prose hidden states were ever stored. Instead of testing three narrow follow-up ideas, we now test the parent idea itself directly on prose.
**Question.** Does a model's error along the directions that separate its own likely next tokens rank the knapsack ahead of the J-search pick at 5.155 and 5.762 GiB (gibibytes), where J ranks it behind?
**Result.** We propose one run of about 5 GPU-hours. It stores final hidden states of the 16-bit model, the knapsack and the J-search pick on 32 government-report documents at four budgets. It then compares the "decision-subspace error" with J and with total error. We propose killing three follow-up ideas (C-0057 to C-0059, which ask where the protection comes from) and parking four more (C-0060 to C-0063), because they all assume an effect that has never been measured.
**Why we think so.** Reasoning only. Archived prose evidence points against the idea: the error in the gap between the top two token logits is larger for the knapsack at both target budgets.
**What would prove it wrong.** The subspace error favouring the J-search pick at either target budget. Or it favouring the knapsack only in hidden-state units but not in logit units, which would make it a normalization artifact.
**Disagreements.** None yet; the other model reviews this at the gate.
**Next.** Queue the 5-GPU-hour prose run, then analyze it. If the idea dies, this thread stops.
~~~

## Research overview

~~~research-md
# Mixed-precision search for long-context models — research overview
## Problem
We seek a benchmark-free method for choosing weight precision, key/value cache precision and pruning under a fixed memory budget. A locked allocation must beat both a sensitivity-based knapsack and a preset grid. On Qwen3-8B with inputs of up to 16,384 tokens, the knapsack beat `s0le` (the archived pick of a search that minimizes output divergence from the 16-bit model on prose, called J) by 0.87 eight-family macro points at 5.155 gibibytes (GiB) (paired 95% interval +0.11 to +1.60) and by 1.06 at 5.762 GiB (+0.38 to +1.75). It lost by 1.31 at 4.548 GiB and by 0.74 at 5.357 GiB. Every fidelity-to-FP16 reading tried so far ranks the knapsack behind `s0le` at the two target budgets. C-0003 records that perfect retrospective selection among five independent archived configurations still falls short of the knapsack there. Success requires positive lower bounds against both baselines on fresh items from six task families, plus no significant loss on the historical panel.

## What is established
- **Search replicates are unknown.** E-0003 (an audited replay of the Qwen3-8B search) recovered only a few archived first-round proposals per seed, and no replay selected a final allocation.
- **Shuffle agreement is refuted.**
  - Shuffle agreement as a reference-free metric (C-0042) is refuted by E-0012 and E-0015 (audited synthetic shuffle probes): the configuration that repeated its answers more often was the benchmark loser.
  - On code-word lookup prompts the first token measured answer format, not retrieval (C-0068). On classification prompts agreement did not separate the configurations (C-0070).
- **Decision-subspace error on synthetic prompts.** E-0011 measured C-0039 (decision-subspace error) on synthetic prompts. The predicted pattern held at neither target budget, and the knapsack had lower total error there (C-0064). This was audited except for provenance records.
- **Per-task reporting.** Verified papers motivate per-task and per-position reporting: [HELMET, arXiv:2410.02694](https://arxiv.org/abs/2410.02694) · [LongBench, arXiv:2308.14508](https://arxiv.org/abs/2308.14508) · [Lost in the Middle, arXiv:2307.03172](https://arxiv.org/abs/2307.03172)

## Current hypotheses
- **C-0039** (the knapsack's error avoids the hidden-state directions that separate the model's own likely next tokens on prose): hypothesized, reasoning only. Archived prose evidence points against it: the top-two logit-gap error is higher for the knapsack (C-0065). A new 5-GPU-hour prose run compares it with J and with total error at four budgets. Two rival explanations are tested in the same run: the projection merely tracks total error (C-0071), or a reversal appears only in hidden-state units and not in logit units (C-0072).
- **C-0046** (the knapsack lies in the far tail of a uniform feasible sample): tested by E-0013, which is queued. That run answers whether any admissible configuration beats the knapsack.
- **C-0041 and C-0047/C-0048** (compression correcting 16-bit reference errors): tested by E-0014, which is queued.
- **Retrieval mechanisms** C-0043, C-0054, C-0055 and C-0056, and search-seed near-ties (C-0033): hypothesized, untested.
- Lower-priority diagnostics cover class preference, repeated queries and calibration draws.

## Tried and dropped
- **Earlier selectors:** reweighted prose divergence; margin and spectral selectors; total centred-logit error as a selector (it failed its no-harm gate); synthetic retrieval selectors; reference-based context-response scores; format-failure explanations.
- **Shuffle agreement:** without a correctness anchor it rewards stable errors (C-0042; its follow-ups were parked).
- **Variants of C-0039:** C-0057 (each prefix's own competitors get extra protection), C-0058 (protection follows the leading token) and C-0059 (protection spans shared plausible tokens) were killed, because they assume a prose effect that was never measured. C-0060 to C-0063 were parked; the stored states of the new run can test them at no GPU cost.
- **Knapsack-derived configurations:** part swaps and knapsack hybrids are outside scope.

## Open questions and next step
- **Does any admissible configuration beat the knapsack?** We don't know yet. E-0013 answers it.
- **Does decision-subspace error on prose avoid J's mistake?** We don't know yet. The 5-GPU-hour prose run answers it; if the score fails, the thread stops.
- **New candidates:** the main thread must propose new theory-derived metrics or search methods that are neither divergence variants nor self-consistency variants.
~~~

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0039
    key_solution: null
    why: "The prose run decides whether decision-subspace error is the first benchmark-free score that ranks the knapsack correctly where J fails."
```

## Parking lot
- If L (logit-scale error on each position's own competitors) alone reverses where TR does not, a "competitor-restricted TR" could be raised at A. Check it against the no-J-variant rule and G-0085 (the closed TR selector) first.

## Vote
The targets (C-0057, C-0058, C-0059) all assume a prose effect that has never been measured, and the PI asked for no more variants of C-0039. So I kill them and park the other four children (C-0060 to C-0063). The single decisive measurement is the prose full-sample test of C-0039 against J and total error at four budgets. It costs about 5 GPU-hours, kills C-0039 cheaply if the score repeats J's error, and stores states that make every parked child testable for free. My prior is low, so the priority is normal rather than high. E-0013 (the uniform-sample run) remains the project's highest-value pending result.

```vote
next: A
focus: [C-0039, C-0071, C-0072]
reason: "Queue the 5-GPU-hour prose test of whether error along the model's own decision directions ranks the knapsack correctly where J fails; kill three unmeasured follow-up ideas (C-0057 to C-0059) and park four more (C-0060 to C-0063)."
est_cost_gpu_h: 5
unresolved_fatal: []
kill: [C-0057, C-0058, C-0059]
park: [C-0060, C-0061, C-0062, C-0063]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```

Sources:
- [LFQ: Logit-aware Final-block Quantization (arXiv:2605.29756)](https://www.alphaxiv.org/abs/2605.29756)
- [Beyond Outliers: Data-Free Layer-wise Mixed-Precision Quantization (arXiv:2603.17354)](https://arxiv.org/pdf/2603.17354.pdf)
- [RSAVQ: Riemannian Sensitivity-Aware Vector Quantization (arXiv:2510.01240)](https://arxiv.org/pdf/2510.01240)
- [Flat Score, Amplified Failures (arXiv:2607.27275)](https://arxiv.org/pdf/2607.27275)
- [MXSens (arXiv:2607.17733)](https://arxiv.org/pdf/2607.17733)