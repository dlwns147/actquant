# Synthesis: iteration 2, Stage S1 (Diagnose)

This version addresses all seven issues in `check_feedback.md`. The last section of this note maps each issue to its fix. The sources are `candidates/A.md` and `candidates/B.md`. They were judged blind by `reviews/R1.md`, which preferred A, and `reviews/R2.md`, which preferred B. [OBS:reviews/R1.md] [OBS:reviews/R2.md] Neither review suspected fabrication in either candidate. Citations were re-checked in this session, and every arXiv or DOI title below matched its record.

---

## 1. Convergent

Both candidates support the following points. Agreement between them is not evidence.

- **Same three studies, same order, all diagnostics.** Both rank the studies the same way:
  1. C-0014: a fresh-item inventory and a joint power audit for §7.
  2. C-0020: whether the TREC coarse gain is a class-preference offset or better discrimination.
  3. C-0021: blinded entity-level RAG adjudication.

  Neither proposes a method or a metric. [OBS:candidates/A.md] [OBS:candidates/B.md]
- **C-0014 design core.**
  - Deduplicate across splits, including LongBench-E.
  - Resample task-prompt clusters, carrying every arm, comparator and budget together.
  - Estimate the probability that the full §7 rule passes against **both** knapsack and grid. That means positive lower bounds at both targets and no significant loss elsewhere.
  - Report the gain needed for 80% joint power (δ80).
  - Treat the paired variance of a new pick as unknown or arm-specific, not as the `s0le` value.

  Both cite [FACT:arXiv:2411.00640] *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*. B adds [FACT:arXiv:2407.09141] *Accuracy is Not All You Need* for arm-specific flip rates. A notes that R9's pooled SE of 0.183 differs from the target-specific SEs of about 0.38 and 0.35. [OBS:prev/synthesis.md]
- **C-0020 invariance.** For a fixed label map and class pair (a, b), define r(q) = log P(a⏎|q) − log P(b⏎|q). A constant pair offset leaves the ordering of questions unchanged, so pairwise AUROC on r is exactly invariant while accuracy can change. [INFER]
  - Both candidates cite [FACT:arXiv:2102.09690] *Calibrate Before Use: Improving Few-Shot Performance of Language Models*.
  - Both first check whether the archive holds terminated scores for all six labels. [OBS:context/codex_rounds/R17_review_by_codex.md]
- **C-0021 design core.** Pair generations by prompt hash, blind the arm and the scorer, and adjudicate **every pair of differing answers, including scorer ties**. Identical outputs contribute zero. Report results per task and per budget. Both cite [FACT:arXiv:2109.05289] *What's in a Name? Answer Equivalence For Open-Domain Question Answering*. The 5.762 record shows 22 knapsack-only vs 15 `s0le`-only successes, exact p = .324. [OBS:context/codex_rounds/R18_review_by_codex.md]
- **Scope guard.** Both treat a TREC or RAG answer as task-specific. Neither lets verdict-family data become a selection score or a calibration object (CHARTER §3). [OBS:candidates/B.md] [INFER]

## 2. Divergent

These points come from one candidate only and survived review. Reviewer fixes are folded in.

**From A**
- **A1. Historical replay audit (C-0014).** Reconstruct each task score and the 8-family macro from archived generations at every budget. Audit prompt hashes. On historical discordant rows, audit generated tokens, output types and the available gold-span log probabilities. A mismatched prompt or scoring convention disqualifies that contrast as a variance estimate. [OBS:candidates/A.md] R2 kept this. [OBS:reviews/R2.md] *It is restored in the preregistration as step S1, with results per task and per budget.*
- **A2. Inconclusive outcome for missing provenance or covariance.** When unmatched records prevent estimating a needed covariance, C-0014 stays open and the missing manifest is named. [OBS:candidates/A.md] R1 kept this. [OBS:reviews/R1.md] *It is restored as outcome I.*
- **A3. Simultaneous target bounds, a stated multiplicity convention, and variance-range power curves.** [OBS:candidates/A.md] R1 required these to be fixed before the run. [OBS:reviews/R1.md]
- **A4. C-0014 known-answer checks** [OBS:candidates/A.md], all kept by R2:
  - an exposed item re-inserted under a different split ID adds zero fresh items;
  - comparing an arm with itself gives zero difference on every resample;
  - replay recovers the recorded estimates.
- **A5. TREC contrast against FP16 on verdict questions, at both targets.** This is the contrast the C-0008 anomaly actually concerns (knapsack 0.789 vs FP16 0.680). [OBS:knowledge/claims.jsonl] R1 judged this the identifying comparison. [OBS:reviews/R1.md] A also specifies:
  - equal pair weights fixed in advance;
  - intervals clustered by original question across maps;
  - per-map generated class IDs, invalid outputs, frequencies and confusions.
- **A6. TREC branch for question-dependent change without resolved improvement.** In this branch C-0020 stays open, and a near-zero mean ordering change alone does not establish offsets. [OBS:candidates/A.md] R1 kept this.
- **A7. Deterministic TREC fixtures.** A constant large enough to flip an argmax must leave every pairwise ordering unchanged. A cross-label score swap must change the ordering in the predicted direction. [OBS:candidates/A.md]
- **A8. RAG coding and its interpretation:**
  - code the asserted entity, valid aliases, incidental mentions, contradictions and unresolved cases;
  - bound unresolved cases in both directions;
  - join the stored first-gold span log probability to each **adjudicated output type**;
  - fixtures: an explicit rejection of the gold entity gets no credit, and swapping arm labels exactly reverses the sign.

  A's narrow reading: a surviving advantage alongside lower first-gold probability shows an *endpoint discrepancy* for that cell. [OBS:candidates/A.md] Both reviews preferred this wording. [OBS:reviews/R1.md] [OBS:reviews/R2.md]

**From B**
- **B1. Fresh-item inventory details.**
  - Exclude items in the calibration sets (RULER, LBE), HELMET-50 runs and the R17 rename run.
  - Deduplicate by **normalized query text**.
  - Keep only items that fit 16K.
  - Check whether `json_kv` can be regenerated.
  - Check LongBench-E overlap by hash. [FACT:arXiv:2308.14508] *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*.

  The fact that 200 TREC rows give only 175 / 152 unique hashes is correct. Its source is `context/PROJECT_recent.md` / `context/LEDGER.md` (G-0139/G-0140), **not** the R17 review. [OBS:reviews/R2.md] [OBS:knowledge/graveyard.jsonl]
- **B2. Arm-specific paired SDs against both comparators.** Use the five independent arms vs knapsack and vs grid. Rescale per-item SDs from HELMET-50-only arms; do not extrapolate them as CIs. [OBS:candidates/B.md]
- **B3. Extra outputs.** Report the false-loss probability under a tie and the correlation across budgets. [OBS:candidates/B.md] R1 and R2 kept both.
- **B4. Reference values 1.0 and 1.3 macro points.** These are planning references, not feasibility bounds. 1.0 is roughly the oracle shortfall of the independent pool (C-0003). 1.3 is the largest knapsack−`s0le` gap at any budget (C-0001). [OBS:candidates/B.md] [INFER]
- **B5. More C-0014 known-answer checks:**
  - reproduce C-0001's four intervals within ±0.05;
  - a planted synthetic arm's power must match analytic power;
  - 20 seeded used items must all be flagged;
  - 3 bootstrap seeds must give identical decisions. [OBS:candidates/B.md]
- **B6. TREC populations and offsets.**
  - P-main: 500 held-out TREC-coarse train-split questions. Using them consumes no fresh verdict items.
  - P-verdict: the 175 unique verdict questions under identity plus the 3 R17 maps.
  - Offset-corrected accuracy split, with offsets cross-fitted. Per R2, fit them by log-likelihood as in batch calibration, not by accuracy. [FACT:arXiv:2309.17249] *Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering*. [OBS:reviews/R2.md]
  - Compare class-indexed with name-indexed offsets across R17 maps; this links to C-0013.
  - Report invalid-label mass and per-class frequency and recall.

  Supporting literature on label bias in full-precision LLMs: [FACT:arXiv:2305.19148] *Mitigating Label Biases for In-context Learning*; [FACT:arXiv:2405.02743] *Beyond Performance: Quantifying and Mitigating Label Bias in LLMs*.
- **B7. Greedy vs constrained-argmax agreement threshold of ≥ 95%.** [OBS:candidates/B.md] R1 asked for this agreement to be reported before a generated gain is attributed to scores. [OBS:reviews/R1.md] *It is restored with an explicit consequence (§5, item 2).*
- **B8. Costed GPU fallback for TREC.** Score all six terminated labels on the `tests/rename_probe.py` path: about 6,000 prompts, about 3.3 L40S-h, capped at 5 GPU-h. The cost drops to about 1.4 h if the scores are already stored. A CPU Step 0 comes first. [OBS:candidates/B.md] Per R1, time one complete prompt per arm before trusting the estimate.
- **B9. Consequence if the offset account holds.** No FP16-fidelity reading could reward a class-preference shift that FP16 plus the same offsets reproduces. That bears on C-0002. [INFER] Corrected share (R2): TREC coarse and fine explain about 59% and 70% of the HELMET deficits **respectively**. This is not a 59–70% range for coarse alone, and it must be re-derived per budget before entering the ledger. [OBS:knowledge/graveyard.jsonl] (G-0140)
- **B10. Literature gap, corrected.** No study was found on how quantization changes ICL label bias *versus discrimination*. [OBS:candidates/B.md] The nearest neighbour, found by R2 and verified here, is [FACT:arXiv:2405.00632] *When Quantization Affects Confidence of Large Language Models?*. It reports that 4-bit GPTQ lowers confidence in correct answers, mostly on items the full-precision model already found hard. It does not separate per-class offsets from ordering, so the gap stands. [OBS:reviews/R2.md] [INFER]
- **B11. RAG additions.**
  - Model adjudicators in **fresh sessions** that see only the question, the alias list and the answers (R2's fix: the project's own agents know the arm history).
  - 20 seeded fixtures, requiring ≥ 19/20 correct and κ ≥ 0.8.
  - Report the share of knapsack wins that use a **non-first alias** (descriptive; R2 3e).
  - The record shows +2.1 pp at 5.155. [OBS:context/PROJECT_recent.md] B's "about +17 / 800" is an untagged derivation.
  - A follow-up scoring alias mass (1–3 A100-h) runs only if adjudication resolves a difference.

  B also cites [FACT:arXiv:2305.06984] *Evaluating Open-Domain Question Answering in the Era of Large Language Models*.
- **B12. Parking lot.** C-0015 (crossed AWQ draw × allocation contrast); C-0016 (matched FP16 A100 verdict, about 4 A100-h); TREC fine and Banking77, only if the offset account holds on coarse. [OBS:candidates/B.md]

## 3. Conflicts

These are not resolved by argument. Each row names the cheapest action that would settle it.

| # | Conflict | Cheapest resolving action · cost |
|---|---|---|
| K1 | **TREC comparator and population.** A: knapsack vs FP16 on verdict questions. B: knapsack vs `s0le` on train-split questions. R1 rated B's ratio fatal for identifying the above-FP16 anomaly. R2 valued P-main because it consumes no fresh items. | Score FP16, `s0le` and knapsack on **both** P-verdict and P-main in the same run. Report the knapsack−FP16 contrast (primary, P-verdict) next to knapsack−`s0le` (secondary). Whether the gap replicates on P-main is measured, not argued. **≤ 5 L40S-h**, or **0** if Step 0 finds the scores stored. |
| K2 | **Can the pure-offset account ever be supported?** A: offsets can only be rejected. R2: an effect-size split plus an equivalence bound is needed. B: ratio R. | **0 GPU-h, CPU minutes.** Run three deterministic fixtures through the registered classifier: a constant offset, an ordering-preserving question-dependent transform, and a cross-label swap. Each must land in its own branch (§5, item 2). |
| K3 | **Who adjudicates RAG.** A: two human readers, unnamed and untimed (R2 3d). B: Claude and Codex (R2: not independent). | Run B's 20 seeded fixtures on fresh-session model adjudicators. Have one human reader score a random 40-pair blinded subsample and report agreement. **0 GPU-h, about 1–2 human-hours** (estimate; the PI's time is scarce per CHARTER §1). |
| K4 | **Is 5.762 informative for RAG?** B: no (37 discordant items). R1: reopened scorer ties can change that count. | The adjudication itself, at both budgets. The judgment uses the blinded directional counts, the paired interval and the ambiguity bounds. **0 GPU-h.** |
| K5 | **C-0014 decision thresholds.** A uses ranges (R2: too vague). B uses 200 items per family plus δ80 cutoffs (R1: no basis for a blocking decision; R2: the 200 rule fails LongBench almost by construction). | The inventory itself, with mutually exclusive outcomes fixed in advance (prereg). PI involvement is triggered only when a change to the §7 gate is proposed. **About 2–4 CPU-h.** |
| K6 | **Does TREC (P2) outrank RAG (P3)?** R2: A's P2 most likely stops at the coverage check. R1: P2 directly tests the anomaly. | CPU Step 0: check whether `save/rename` holds all six terminated scores. **CPU minutes.** If not, P2 costs the K1 run. |

## 4. Dropped

Each item was removed or corrected for the reason a review gave.

| Item | Source | Reason |
|---|---|---|
| H-null on P-main ⇒ "winner's curse" and weakening C-0008 | B | R1 fatal; R2 3b. A failure to replicate on train-split prompts does not bear on the verdict items. C-0008 can be weakened only if **P-verdict** also fails to replicate. |
| Hand–Till M on normalized probabilities as "exactly invariant" | B | R1 fatal; R2 3a gave a counterexample ([FACT:doi:10.1023/A:1010920819831] *A Simple Generalisation of the Area Under the ROC Curve for Multiple Class Classification Problems*). Replaced by AUROC on the pairwise conditional log-odds r. |
| Ratio R (knapsack − `s0le`) as the statistic that identifies the mechanism | B | R1 fatal: wrong comparator, and unstable when the raw gap is small. Kept only as a secondary descriptive statistic. The primary contrast is now against FP16 (K1). |
| "+1 nat, M unchanged" and random-noise known-answer checks | B | R1: a fixed +1 nat can leave every winner unchanged, and noise can improve an ordering by chance. Replaced by deterministic fixtures (A7, F1–F3). |
| −6.06 vs −6.10 as the TREC numerical tolerance | B | R1: that pair is `json_kv` at 4.548. The tolerance is now measured by re-scoring stored items on the same hardware. |
| Blocking PI checkpoint triggered by fixed thresholds | B | R1 fatal. A larger MDE informs planning only. PI involvement now applies only when a §7 or verdict-design change is proposed (CHARTER §9). |
| A uniform minimum of ≥ 200 / < 100 items per family as decisive | B | R1 and R2 (3f). Replaced by per-task coverage, where zero eligible clusters means the item-limited outcome, and power computed at the actual counts. |
| "First-gold log-prob is an invalid RAG endpoint for all later diagnoses" | B | R1 and R2 (3e) found this overreaching. Narrowed to an endpoint discrepancy for the measured cell. |
| Non-first-alias share as a *prediction* of H21-A | B | R2 3e: not implied by H21-A. Kept only as a descriptive count. |
| "5.762 cannot resolve," based on the original 37 discordances | B | R1: reopened ties change the count. Replaced by the count-based rule in K4 and §5, item 3. |
| "Pure offset: shift constant to numerical precision" | A | R2 3a: unreachable between two quantized networks. Replaced by a margin-based equivalence test plus a question-dependence check. |
| Coarse "59–70%" share; 175/152 attributed to the R17 review | B | R2: misreading (corrected in B9) and wrong source (corrected in B1). |

## 5. Ranked shortlist (S1 experiments)

**1. C-0014 audit: inventory, historical replay and joint §7 operating characteristic (A+B). 0 GPU-h, ≤ 4 CPU-h.** [INFER] It decides whether any future prospective result at the two targets can be interpreted, including the §8 uniform-sample branch. It is preregistered below. Its key properties:
- The simulated pick has **one mean per budget**.
- The knapsack and grid contrasts are derived from the measured baseline gap.
- Historical residuals are recentred **before** clusters are drawn.
- Each seed advances one random stream across all replicates.
- The planted-effect check is validated against the analytic MVN probability of the same decision event.
- There is an explicit inconclusive outcome, and a censored-δ80 rule for when the power curve never reaches 80%.

**2. C-0020 TREC offset vs ordering (B's data plan with A's contrast and fixtures). CPU Step 0, then ≤ 5 L40S-h only if scores are missing.** [INFER]

*Arms, populations, budgets.* FP16, `s0le` and knapsack at 5.155 and 5.762. P-verdict (175 unique questions × 4 maps) is primary. P-main (500 train-split questions) is for replication.

*Statistics per pair (a, b), map and budget:*
- **ΔO:** the change from FP16 in pairwise AUROC on r, with half credit for ties.
- **G_res:** knapsack accuracy minus the accuracy of FP16 after cross-fitted log-likelihood class offsets.
- **κ_q:** the SD of the per-question shift r_knap(q) − r_FP16(q) after removing the pair constant, divided by the between-question SD of r_FP16.

All intervals are clustered by question across maps, with shared coarse/fine queries forming one cluster. Report the number of distinct questions per class for each pair.

*Equivalence margins, fixed in advance:*
- ε_O = 0.02, from B.
- ε_acc = 0.02, about one-fifth of the 0.109 anomaly; a smaller residual would not change how the task is attributed.
- ε_κ = 0.10, bounding a question-dependent shift at a tenth of FP16's between-question spread. It must exceed the hardware re-score noise floor, which is measured first.

*Attainable precision* is reported separately, before any outcome is read: the expected CI half-widths for ΔO and G_res at the realized question counts.

*Outcomes:*
- **Offset-sufficient (C-0024):** the 90% CIs of ΔO and G_res lie within ±ε, and the upper bound of κ_q is ≤ ε_κ.
- **Discrimination (C-0025):** ΔO has a positive lower bound at 5.762, with matching direction at 5.155 and under renaming.
- **Ordering-preserving but question-dependent (C-0026):** ΔO is within margin but κ_q exceeds ε_κ.
- **Otherwise inconclusive:** C-0020 stays open (A's outcome), with the attainable precision recorded.

*Fixtures (CPU, run first). Each must land in its own branch:*
- **F1:** a constant class offset that flips an argmax lands in offset-sufficient.
- **F2:** r′ = 1.5·r + c preserves ordering and AUROC and shifts frequencies. It must **not** be classified as offset-sufficient; it should land in C-0026.
- **F3:** a cross-label score swap lands in discrimination, in the predicted direction.

*Gate on generated accuracy (B7, restored).* Constrained argmax must agree with greedy generation on ≥ 95% of items for every arm × budget × map. Otherwise, conclusions cover only score-based accuracy. The generated-accuracy gain cannot then be attributed to terminated-label scores, and that part of C-0020 stays open, naming the disagreeing cells.

*Secondary:* class- vs name-indexed offsets across maps, invalid-label mass, per-class recall and frequency, and knapsack−`s0le` R (descriptive).

**3. C-0021 blinded RAG adjudication at 5.155 and 5.762 (A's coding and fixtures plus B's adjudicators and fixtures). 0 GPU-h, plus 1–2 human-hours for the K3 check.** [INFER]

*Per task × budget, report:*
- the directional counts n⁺ and n⁻;
- the exact paired interval for (n⁺ − n⁻)/N over all items;
- ambiguity bounds, with unresolved cases assigned wholly to each side in turn.

*Resolution judgment, made at each budget from these numbers only (not from the original scorer's discordance count):*
- **C-0027 (real edge):** the lower bound is > 0 under both ambiguity assignments.
- **C-0028 (scorer artifact):** the point estimate is ≤ 0 and the upper bound is below the archived scorer net under both assignments, with the directional corrections documented.
- **Otherwise (A's explicit outcome):** C-0021 stays open with the interval and the ambiguity bounds.

*Also:* join first-gold span log-prob to the adjudicated output type, and report the non-first-alias share. The 1–3 A100-h alias-mass follow-up runs only if a budget resolves.

*Parking lot (B12):* C-0015, C-0016, TREC fine and Banking77.

**Why the top proposal beats the others.** [INFER] All three are nearly free in GPU terms, so the ranking is by how much each result changes interpretation. Item 1's outcome determines whether *any* prospective win or null against both baselines is interpretable, and it is the only one that can lead to a §7 gate change. Item 2 tests the largest single component of the target-cell deficit and could explain why fidelity metrics fail (C-0002), but it may need up to 5 L40S-h. Item 3 is free in GPU terms but needs human time, and its effect is a small net count.

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0014","status":"open","notes":"Iter-2 S1 prereg: per-task fresh inventory + historical replay audit (tokens, output types, gold-span lp on discordant rows per task/budget) + joint section-7 operating characteristic with one simulated pick mean per budget, contrasts vs knapsack and grid from the measured baseline gap, residuals recentred before cluster resampling. Competing hypotheses C-0022 (item-limited) and C-0023 (variance-limited). Outcome I (missing covariance, grid outputs or unresolved exposure) keeps C-0014 open with the missing inputs named."}
{"op":"update","id":"C-0020","status":"open","notes":"Iter-2: primary contrast knapsack vs FP16 on P-verdict (175 x 4 maps) at 5.155/5.762; P-main (500 train-split) is replication only. Pairwise log-odds AUROC (not probability Hand-Till). Equivalence margins eps_O=0.02, eps_acc=0.02, eps_kappa=0.10; fixtures F1 constant offset, F2 ordering-preserving question-dependent transform, F3 cross-label swap. Greedy vs constrained agreement >=95% required to attribute generated gain to terminated-label scores. Competing hypotheses C-0024/C-0025/C-0026; indistinguishable accounts leave C-0020 open."}
{"op":"update","id":"C-0021","status":"open","notes":"Iter-2: resolution judged at each budget (5.155 and 5.762) from blinded directional counts, exact paired interval and ambiguity bounds, not from the original scorer's 37 discordances. Competing hypotheses C-0027/C-0028; otherwise C-0021 stays open with interval and bounds."}
{"op":"update","id":"C-0008","status":"observed","notes":"Iter-2: weaken only if the knapsack-FP16 TREC coarse gap fails to replicate on the verdict questions (P-verdict); non-replication on train-split P-main does not bear on it. Coarse/fine explain ~59%/~70% of HELMET deficits respectively (G-0140), to be re-derived per budget."}
{"op":"add","id":"C-0022","kind":"hypothesis","statement":"Fresh-item scarcity limits the prospective joint verdict: at least one required HELMET or LongBench-16K task has zero eligible fresh clusters after deduplication by normalized query and source-text hash across all prior verdict, diagnostic and calibration manifests (including LongBench-E).","status":"hypothesized","evidence":[{"type":"log","ref":"context/PROJECT_recent.md"},{"type":"citation","ref":"arXiv:2308.14508"}],"parents":["C-0014"],"predictions":["The inventory reports zero eligible fresh clusters for at least one required task (LongBench tasks were used at full size)."],"falsified_by":"Every required task has at least one verified eligible fresh cluster with zero unresolved-provenance items.","source":"both"}
{"op":"add","id":"C-0023","kind":"hypothesis","statement":"Paired variance and dependence limit the joint verdict: with full fresh coverage, the margin over the stronger baseline at both targets needed for 80% joint section-7 power (delta80) exceeds 1.3 macro points or is censored above 3.0, or the probability of at least one significant non-target loss when the pick ties the stronger baseline exceeds 0.25.","status":"hypothesized","evidence":[{"type":"log","ref":"context/codex_rounds/R9_codex.md"},{"type":"citation","ref":"arXiv:2411.00640"},{"type":"citation","ref":"arXiv:2407.09141"}],"parents":["C-0014","C-0001"],"predictions":["delta80 > 1.3 (or censored) for the median variance-source arm, or false-loss probability > 0.25."],"falsified_by":"delta80 <= 1.0 for every variance-source arm and false-loss probability <= 0.10 under the primary gap scenario.","source":"both"}
{"op":"add","id":"C-0024","kind":"hypothesis","statement":"A per-pair constant class-preference offset accounts for the knapsack's TREC coarse gain over FP16 under each fixed label map.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2102.09690"},{"type":"citation","ref":"arXiv:2309.17249"},{"type":"log","ref":"context/codex_rounds/R17_review_by_codex.md"}],"parents":["C-0020","C-0008","C-0013"],"predictions":["90% CIs of the pairwise log-odds AUROC change (vs FP16) and of the residual accuracy gap after cross-fitted log-likelihood offsets lie within +/-0.02, and the upper bound of the question-dependent shift ratio kappa_q is <= 0.10."],"falsified_by":"Any margin exceeded with a resolved interval; equal AUROC and shifted class frequencies alone do not support it (fixture F2).","source":"both"}
{"op":"add","id":"C-0025","kind":"hypothesis","statement":"Compression allocation improves within-pair question ordering (class discrimination) on TREC coarse relative to FP16.","status":"hypothesized","evidence":[{"type":"log","ref":"context/PROJECT_recent.md"},{"type":"citation","ref":"arXiv:2405.00632"}],"parents":["C-0020","C-0008"],"predictions":["Positive lower bound on the pairwise log-odds AUROC change, knapsack minus FP16, at 5.762 on P-verdict, with the same direction at 5.155 and under renaming."],"falsified_by":"The AUROC change has an upper bound at or below zero, or lies within the +/-0.02 equivalence margin.","source":"both"}
{"op":"add","id":"C-0026","kind":"hypothesis","statement":"The TREC coarse gain arises from question-dependent log-odds changes that preserve within-pair ordering (neither a pure offset nor improved discrimination).","status":"hypothesized","evidence":[{"type":"log","ref":"context/codex_rounds/R17_review_by_codex.md"}],"parents":["C-0020"],"predictions":["AUROC change within +/-0.02 while kappa_q exceeds 0.10 above the measured re-score noise floor."],"falsified_by":"kappa_q upper bound <= 0.10, or a resolved AUROC change outside the margin.","source":"A"}
{"op":"add","id":"C-0027","kind":"hypothesis","statement":"At a given target budget, more knapsack generations than s0le generations assert the correct RAG entity under blinded entity-level adjudication including scorer ties.","status":"hypothesized","evidence":[{"type":"log","ref":"context/codex_rounds/R18_review_by_codex.md"},{"type":"citation","ref":"arXiv:2109.05289"},{"type":"citation","ref":"arXiv:2305.06984"}],"parents":["C-0021"],"predictions":["Exact paired-interval lower bound > 0 under both ambiguity assignments at that budget."],"falsified_by":"Point estimate <= 0 with upper bound below the archived scorer net under both ambiguity assignments.","source":"both"}
{"op":"add","id":"C-0028","kind":"hypothesis","statement":"Alias handling or incidental substring matches produced the archived knapsack RAG advantage.","status":"hypothesized","evidence":[{"type":"log","ref":"context/codex_rounds/R18_review_by_codex.md"},{"type":"citation","ref":"arXiv:2109.05289"}],"parents":["C-0021"],"predictions":["Documented directional scorer corrections remove or reverse the net difference: point estimate <= 0 and upper bound below the archived scorer net under both ambiguity assignments."],"falsified_by":"Adjudicated lower bound > 0 under both ambiguity assignments.","source":"both"}
```

```refs-jsonl
{"id":"arXiv:2411.00640","title":"Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations"}
{"id":"arXiv:2407.09141","title":"Accuracy is Not All You Need"}
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
{"id":"arXiv:2102.09690","title":"Calibrate Before Use: Improving Few-Shot Performance of Language Models"}
{"id":"arXiv:2309.17249","title":"Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering"}
{"id":"arXiv:2305.19148","title":"Mitigating Label Biases for In-context Learning"}
{"id":"arXiv:2405.02743","title":"Beyond Performance: Quantifying and Mitigating Label Bias in LLMs"}
{"id":"arXiv:2405.00632","title":"When Quantization Affects Confidence of Large Language Models?"}
{"id":"arXiv:2109.05289","title":"What's in a Name? Answer Equivalence For Open-Domain Question Answering"}
{"id":"arXiv:2305.06984","title":"Evaluating Open-Domain Question Answering in the Era of Large Language Models"}
{"id":"doi:10.1023/A:1010920819831","title":"A Simple Generalisation of the Area Under the ROC Curve for Multiple Class Classification Problems"}
```

```matrix-csv
arXiv:2411.00640,"Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations","LLM benchmark evaluation","Items are draws from a super-population; clustered and paired items","Paired, clustered item-level differences give valid eval uncertainty and power","Statistical methodology with examples","Ignoring clustering or pairing misstates precision","Basis for the clustered joint-power audit of C-0014"
arXiv:2308.14508,"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding","Long-context benchmark","Fixed task item sets; LongBench-E length-balanced variant","Benchmark construction","Benchmark release","Overlap between LongBench and LongBench-E items is possible","Source of the fresh-item overlap check (C-0022)"
arXiv:2309.17249,"Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering","ICL classification calibration","Contextual bias is an additive per-class prior","Removing an estimated per-class offset corrects label bias","Empirical study across LLMs and tasks","Bias that is not a constant offset is not removed","Log-likelihood offset fitting for the C-0024 test"
arXiv:2305.19148,"Mitigating Label Biases for In-context Learning","ICL classification","Label bias includes vanilla-label, context-label and domain-label types","Domain-context calibration reduces label bias","Empirical study","Calibration may not remove input-dependent bias","Full-precision precedent for label bias in ICL"
arXiv:2405.02743,"Beyond Performance: Quantifying and Mitigating Label Bias in LLMs","LLM classification","Label bias measurable separately from accuracy","Bias metrics and mitigation","Empirical study across tasks","Accuracy alone hides label bias","Supports separating offset from discrimination on TREC"
arXiv:2405.00632,"When Quantization Affects Confidence of Large Language Models?","4-bit GPTQ LLMs","Full-precision confidence as reference","Quantization lowers confidence in true labels, mostly on items already uncertain","Empirical comparison across models","Does not separate per-class offsets from ordering","Nearest neighbour of the C-0024/C-0025 gap"
arXiv:2109.05289,"What's in a Name? Answer Equivalence For Open-Domain Question Answering","Open-domain QA scoring","Gold annotations can omit equivalent names","Expanded alias coverage changes measured correctness","QA evaluation with additional aliases","A valid entity answer may receive no credit","Motivates blinded adjudication including scorer ties (C-0027/C-0028)"
arXiv:2305.06984,"Evaluating Open-Domain Question Answering in the Era of Large Language Models","Open-domain QA with LLMs","Lexical matching approximates correctness","Lexical matching misjudges LLM answers","Manual evaluation of model outputs","Long or paraphrased answers mis-scored","Supports entity-level adjudication of RAG outputs"
doi:10.1023/A:1010920819831,"A Simple Generalisation of the Area Under the ROC Curve for Multiple Class Classification Problems","Multiclass classifier evaluation","Ranks examples by estimated class probability","Pairwise-averaged AUC (M)","Methodology","Normalized-probability ranks can change under another class's logit offset","Reason C-0020 uses pairwise log-odds AUROC instead"
```

~~~prereg
# Preregistration — E-TBD: Fresh-item inventory, historical replay audit and joint §7 operating characteristic

- Type: diagnostic
- Target claims: C-0014; competing hypotheses C-0022 (item-limited), C-0023 (variance-limited); informs C-0011
- Question (one sentence): How many eligible fresh verdict items exist per task, and how large a margin over the stronger baseline at both target budgets would the full §7 rule detect with 80% joint power against both knapsack and grid, given the observed paired variance and dependence?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0022 item-limited | ≥1 required task has 0 eligible fresh clusters | every required task has ≥1 verified eligible cluster and 0 unresolved items |
| C-0023 variance-limited | with full coverage, δ80 > 1.3 (or censored > 3.0) for the median variance-source arm, or P(≥1 false loss \| pick ties stronger baseline) > 0.25 | δ80 ≤ 1.0 for every source arm and false-loss ≤ 0.10 |
| Adequate (negation of both) | full coverage, δ80 ≤ 1.0 for every source arm, false-loss ≤ 0.10 | either hypothesis above holds |

Reference values (planning only, not feasibility bounds): 1.0 ≈ oracle shortfall of the independent pool (C-0003); 1.3 ≈ the largest knapsack − s0le macro gap (C-0001).

## Design
- **Manipulated variable:** none (audit). The simulated margin δ ∈ {0, 0.25, …, 3.0} macro points over the stronger baseline at T = {5.155, 5.762}, and 0 elsewhere.
- **Scenario (one simulated pick mean per budget):**
  - gap_b = paired macro mean of (knapsack − grid) on historical items at budget b.
  - μ_P(b) = max(μ_K(b), μ_G(b)) + δ·1[b∈T].
  - Planted contrast means: m_K(b) = max(0, −gap_b) + δ·1[b∈T] and m_G(b) = max(0, gap_b) + δ·1[b∈T].
  - δ80 is defined along this scenario.
  - Sensitivity: the same calculation with gap_b at each end of its paired 95% CI.
- **Controlled:**
  - fixed 8-family macro weights;
  - task-prompt cluster resampling, carrying all budgets and both contrasts together;
  - TREC coarse and fine items that share a query form ONE cluster;
  - A100 contrasts only.
- **Decision event per replicate (§7):** PASS = (all 4 target contrasts {K, G} × T have one-sided lower bounds > 0 at simultaneous 95%, Bonferroni α = 0.05/4 each) AND (no significant loss among the 16 non-target contrasts).
  - Loss test: one-sided at α = 0.05, Holm-adjusted across the 16 (primary).
  - Unadjusted per-test α = 0.05 is reported as a secondary.
  - SEs are linearized and cluster-robust.
- **Strongest simple baseline:** independence-assumption normal power using the C-0001 SEs.
- **Data:**
  - stored item-level outputs of the intact arms (knapsack, grid, s0le, rjsd, sgap, genome, cpf) at the 10 budgets;
  - HELMET and LongBench(-E) source files;
  - calibration sets (RULER, LBE);
  - HELMET-50 and R17 manifests;
  - logit passes.

  Fresh answers stay sealed.
- **Variance-source arms:** the independent arms whose contrasts with BOTH knapsack and grid are complete (same items, all 10 budgets, every required task) and not disqualified by S1. HELMET-50-only arms are reported descriptively (per-item SD), not used as sources.
- **Seeds:** 3 (s = 1, 2, 3). One `numpy.random.Generator` per seed, created once and advanced across all replicates, δ values and scenarios. R = 2000 replicates per (scenario, arm, seed, δ).
- **Known-answer / sanity tests (must pass before any outcome is read):**
  1. 20 seeded used items are all flagged as used. A previously exposed item re-inserted under a different split ID adds 0 fresh items.
  2. Replay reproduces the recorded task scores exactly and C-0001's four intervals within ±0.05.
  3. Comparing an arm with itself gives 0 difference on every resample.
  4. Recentring check: at δ = 0, the mean of the simulated contrast estimates is within 3 Monte-Carlo SE of the planted m, AND the across-replicate SD is within 10% of the analytic cluster SE. This shows sampling variation is retained.
  5. Planted synthetic arm: knapsack outputs with randomly chosen wrong items flipped to correct, giving +1.0 macro. The simulated PASS probability must lie within ±0.05 of the analytic MVN probability of the SAME decision event, under the same covariance Σ and the same Bonferroni/Holm rule, at every δ grid point.
  6. The 3 seeds give the identical outcome class.

## Metrics
- **Primary:**
  - per task: eligible / exposed / unresolved fresh-cluster counts;
  - δ80 per (scenario, source arm), linearly interpolated between grid points. If power < 0.8 at every δ ≤ 3.0, report "δ80 > 3.0 (censored)" together with the power at 3.0;
  - P(≥1 significant non-target loss) when δ = 0 (the pick ties the stronger baseline), counted per replicate.
- **Secondary:**
  - per-task paired SD per source arm vs knapsack and vs grid;
  - the correlation matrix across budgets and contrasts implied by Σ;
  - the full power curves;
  - unadjusted-loss-rule results.
  - **Replay audit (S1), per task × budget on historical discordant rows:** generated-token counts, output-type counts (placeholder, repeat, empty, bare "unanswerable", valid-but-wrong label, other), the number of rows with gold-span log-probs available vs missing, and the paired gold-span log-prob difference where available. Plus a list of disqualified contrasts with the reason (prompt-hash or scoring-convention mismatch).

## Decision rule (outcome → next action)
Outcomes are checked in this order and are mutually exclusive.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| **I: inconclusive.** Any of: unresolved-provenance items in a required task; grid outputs missing at any budget; no complete variance-source arm; a known-answer test failing | Joint covariance or exposure cannot be determined | C-0014 stays open, with the missing inputs named. C-0022/C-0023 unchanged | S1: the smallest check that recovers the named input |
| **B: item-limited.** ≥1 required task has 0 eligible fresh clusters | The fresh §7 verdict cannot be formed as specified | C-0022 → supported (audited E). C-0014 answered as a coverage deficit | S2. PI checkpoint (blocking) only if a §7 or verdict-design change is proposed |
| **C: variance-limited.** Full coverage, and δ80 > 1.3 or censored for the median source arm, or false-loss > 0.25 | The verdict is resolvable only for large margins | C-0023 → supported (audited E). C-0022 → refuted. C-0014 answered with δ80 and false-loss values | S2. PI checkpoint only if a gate change is proposed |
| **A: adequate.** Full coverage, δ80 ≤ 1.0 for every source arm and false-loss ≤ 0.10 | A §7 trial is interpretable at effects of planning interest | C-0022 and C-0023 → refuted (audited E). C-0014 answered. C-0011 stays open | S2/S3 with a quantified verdict |
| **D: sensitivity-dependent.** Anything else (δ80 between 1.0 and 1.3, or the class changes across source arms or gap endpoints) | Precision depends on the future pick's variance or on the baseline gap | C-0014 open, with the δ80 range by source and scenario. C-0022 → refuted if coverage is full | S1: the smallest check that narrows the range |

## Budget
- Max GPU-hours: 0. CPU ≤ 4 h on `cpu-max10` / `nogpu`; never on the login node.
- Max wall-clock: 1 day.

## Pseudocode
```
TASKS = all HELMET-200 tasks + 8 LongBench-16K tasks; T = {5.155, 5.762}; NT = budgets \ T
# S0 inventory
for t in TASKS:
    elig[t], exposed[t], unresolved[t] = inventory(t)  # normalized query + source-text hash; all splits incl. LongBench-E,
                                                       # verdict/HELMET-50/R17/logit/calibration manifests; 16K fit; json_kv regenerability
run_known_answer_1()
# S1 replay audit (per task x budget)
for arm in INTACT_ARMS: for b in BUDGETS:
    ok[arm,b] = prompt_hashes_match(arm,b) and scoring_convention_match(arm,b) \
                and rescore(archived_generations(arm,b)) == recorded(arm,b)
for (X,C) in [(x,c) for x in INDEP for c in (K,G)] + [(K,G)]:
    for b in BUDGETS: for t in TASKS:
        rows = discordant(X,C,b,t)
        report(t, b, X, C, token_counts(rows), output_types(rows),
               goldspan_available(rows), paired_goldspan_diff(rows))
disq = {(X,C,b) for X,C,b if not (ok[X,b] and ok[C,b])}
run_known_answer_2_3()
# Outcome I checks (never index a disqualified or missing contrast)
missing = [t for t in REQUIRED if unresolved[t] > 0]
missing += [b for b in BUDGETS if not grid_outputs_present(b)]
SOURCES = [X for X in INDEP if all((X,C,b) not in disq and complete(X,C,b) for C in (K,G) for b in BUDGETS)]
if not SOURCES: missing.append("no complete variance-source arm vs both comparators")
if missing or known_answer_failed: return OUTCOME("I", missing)
if any(elig[t] == 0 for t in REQUIRED): return OUTCOME("B", zero_tasks)
# baseline gap and residuals: recentre ONCE on historical data, BEFORE any resampling
gap, gap_lo, gap_hi = paired_macro_mean_ci(K - G)          # per budget
for X in SOURCES: for C in (K,G): for b in BUDGETS: for t in TASKS:
    d = cluster_diffs(X, C, b, t)                           # shared TREC queries = one cluster
    e[X,C,b,t] = d - d.mean()
def planted(delta, g):
    return {(C,b): (max(0,-g[b]) if C==K else max(0,g[b])) + (delta if b in T else 0)
            for C in (K,G) for b in BUDGETS}
for g in (gap, gap_lo, gap_hi):
  for X in SOURCES:
    for s in (1,2,3):
      rng = np.random.default_rng(s)                        # one stream per seed, advanced throughout
      for delta in DELTAS:                                  # 0, 0.25, ..., 3.0
        m = planted(delta, g); n_pass = n_floss = 0
        for r in range(R):
          idx = {t: rng.integers(0, n_clusters[t], size=elig[t]) for t in TASKS}
          est, se = {}, {}
          for C in (K,G): for b in BUDGETS:
            vals = {t: m[C,b] + e[X,C,b,t][idx[t]] for t in TASKS}   # no recentring after resampling
            est[C,b] = macro(vals); se[C,b] = cluster_robust_se(vals)
          tgt_ok = all(est[C,b] - z(1-0.05/4)*se[C,b] > 0 for C in (K,G) for b in T)
          loss = holm(p_one_sided_loss(est, se, [(C,b) for C in (K,G) for b in NT]), 0.05)
          n_pass += tgt_ok and not any(loss); n_floss += any(loss)
        power[g,X,s,delta] = n_pass/R; floss[g,X,s,delta] = n_floss/R
        Sigma = cluster_cov(e[X], elig)                     # same dependence assumptions
        analytic[g,X,delta] = mvn_prob_pass(mean=m, cov=Sigma, rule=same_rule)
      delta80[g,X,s] = first_crossing(power[g,X,s,:], 0.8) or "censored > 3.0"
run_known_answer_4_5_6()   # recentring check; planted arm vs analytic within 0.05; seed agreement
classify A / C / D on (delta80, floss[delta=0]) per the decision rule
```
~~~

---

**Response to the checker's seven issues** (each is fixed in the section named):

1. **Equal-baseline assumption.** The preregistration uses one pick mean per budget and derives m_K and m_G from the measured gap_b. δ80 is defined along that scenario, with the gap's CI ends as sensitivity cases.
2. **Recentring and random streams.** Residuals are recentred once, before resampling. Each seed has one stream advanced across all replicates. False-loss events are counted per replicate. The planted check is compared with the analytic MVN probability of the same event under the same Σ.
3. **Missing covariance and censored δ80.** Outcome I covers missing covariance, grid outputs or exposure, and names the missing inputs; disqualified contrasts are never indexed. When the curve never reaches 80%, δ80 is reported as "> 3.0 (censored)" with the power at 3.0.
4. **A's discordant-row audit.** Restored as step S1: tokens, output types and gold-span log-probs on discordant rows, per task and budget.
5. **C-0024 offset evidence.** Fixture F2 (ordering-preserving, question-dependent) and the κ_q check are added. Equivalence margins are fixed in advance, attainable precision is reported separately, and A's inconclusive branch is retained.
6. **B's 95% agreement threshold.** Restored, with the stated consequence when agreement falls short.
7. **RAG resolution at 5.762.** The judgment at each budget now rests on blinded directional counts, the paired interval and the ambiguity bounds. A's outcome that leaves C-0021 open is explicit.