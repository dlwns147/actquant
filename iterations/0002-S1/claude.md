# S1 Diagnose: iteration 2 proposals (focus C-0014, C-0020, C-0021)

**Scope note.** [OBS:knowledge/claims.jsonl] Proposals 2 and 3 are diagnostics on the knapsack-vs-`s0le` cells. A decisive answer has task-specific scope and moves no target loss by itself. [OBS:prev/synthesis.md] Neither result may become a selection score or calibration object: verdict-family data may only judge or diagnose (CHARTER §3). Each proposal names its nearest previous attempt, as directives 2026-12-02 require.

---

## Proposal 1 (rank 1): Fresh-item inventory and joint §7 power audit (0 GPU-h)

**1. Target.** C-0014. It is a prerequisite for interpreting C-0011 and any prospective trial.

**Nearest previous attempts**
- [OBS:context/PROJECT_recent.md] The 12-01 10:38 verdict power check moved from HELMET-50 to 200 items, for `s0le` vs knapsack only.
- [OBS:prev/synthesis.md] R9's pooled 0.183 SE pooled a fixed contrast over ten budgets, six of them on HELMET-50.
- [OBS:knowledge/graveyard.jsonl] G-0091 (R15 witness test): the hypergeometric design was valid; it was not run because of cost.

None of these inventoried fresh items, or estimated joint power for the full §7 rule against **both** comparators with dependence.

**2. What is measured (CPU only)**

*(a) Fresh-item inventory.* For each of the 8 verdict families and each constituent task:
- Count source items absent from every stored verdict output (`m_helmet200_a100`, `m_lb16k_a100`, HELMET-50 runs, the R17 rename run) and from the calibration sets (RULER, LBE tasks).
- Deduplicate by **normalized query text**, not prompt hash. [OBS:context/codex_rounds/R17_review_by_codex.md] TREC coarse and fine share query text, and 200 rows give only 175 / 152 unique hashes.
- Keep only items that fit 16K.
- Check whether `json_kv` can be regenerated with new seeds or comes from a fixed file. [SPEC] Re-rank (msmarco) and the LongBench tasks may have no fresh items. [OBS:context/PROJECT_recent.md] LongBench 16K was used at full size. Whether LongBench-E holds non-overlapping items is unknown. [FACT:arXiv:2308.14508] LongBench-E is a length-balanced variant of LongBench. Cheapest check: hash overlap.

*(b) Contrast-specific paired variance.*
- Inputs: per-item paired differences at all 10 budgets between each knapsack-independent arm (`s0le`, `rjsd`, `sgap`, `genome`, `cpf`) and the knapsack, and between each of those arms and the grid.
- Output: per-family paired SD, scaled to the 8-family macro with its weights.
- HELMET-50-only arms give per-item SD estimates. These are rescaled to n, not extrapolated as CIs.
- Pairing depends on how often the two arms' answers flip on the same items. [FACT:arXiv:2407.09141] Compressed models can flip many answers at near-equal accuracy, so arm-specific SDs, not the `s0le` value, are the planning quantity.

*(c) Joint operating characteristic of the §7 rule.*
- Resample task-prompt clusters with all arms and budgets carried together, preserving the macro. [FACT:arXiv:2411.00640] This applies clustered, paired-difference inference.
- Estimate P(pass | δ):
  - 4 positive lower bounds: {5.155, 5.762} × {knapsack, grid};
  - and no significant loss at the other 8 budgets × 2 comparators;
  - for a true effect δ at both targets and 0 elsewhere.
- Report δ80 (the MDE at 80 % joint power) at the n allowed by (a). Also report the false-loss probability under a true tie, and the cross-budget correlation ρ.

**3. Predictions**

| Measurement | H14-A adequate | H14-B item-limited | H14-C variance-limited |
|---|---|---|---|
| Fresh eligible items per family | ≥ 200 in all 8 | < 100 in ≥ 1 family | ≥ 200 |
| δ80 at available n | ≤ 1.0 macro | undefined for the missing family | > 1.3 macro |
| P(≥ 1 significant loss elsewhere \| tie) | ≤ 0.10 | — | > 0.25 |

[INFER] The reference values 1.0 and 1.3 are not feasibility bounds; the previous review dropped that framing.
- 1.0 is roughly the oracle shortfall of the independent pool (C-0003: 1.01 / 0.92).
- 1.3 is the largest |knapsack − `s0le`| observed at any budget (C-0001).

A future pick has its own variance, so these numbers are planning quantities.

**4. Smallest setup.** Stored item-level outputs, HELMET and LongBench source files, and one `cpu-max10` job.

**5. Known-answer checks**
- Reproduce C-0001's four intervals from stored outputs within ±0.05 (for example 5.155: +0.87 [+0.11, +1.60]).
- Plant a synthetic arm: knapsack outputs with randomly chosen wrong items flipped to correct, giving +1.0 macro. Simulated power must match the analytic paired-normal power within 0.05.
- Seed 20 known-used items into the candidate list. All 20 must be flagged as used.
- Run 3 bootstrap seeds and require identical decisions.

**6. Cost.** 0 GPU-h, about 1–2 CPU-h.

**7. Ledger consequences**
- **A:** C-0014 is answered. Add an observation (suggest C-0022) with the inventory and δ80. Prospective-trial design becomes concrete, and the next stage is S2/S3.
- **B or C:** C-0014 is answered with a precision deficit. This is a blocking PI checkpoint, because changing the §7 test or the verdict design is a gate change. The same numbers also cost the metric-free uniform sample in the §8 kill criterion (C-0011). Next stage is S2 until the PI rules.

---

## Proposal 2 (rank 2): Is the TREC-coarse gain a class-prior offset or better discrimination? (about 3–4 L40S-h)

**1. Target.** C-0020. It also bears on C-0008 and C-0013.

**Nearest previous attempts**
- [OBS:knowledge/claims.jsonl] R17 renaming (C-0012 falsified by its registered rule; C-0013): errors persist as the same class.
- [OBS:knowledge/graveyard.jsonl] G-0074 (synthetic many-shot margin) and G-0079 (C2 majority-opposing symbolic score).
- The margin family (G-0048, G-0086).

This proposal is not a metric. It tests a structural property that none of those measured: invariance of the knapsack's gain to per-class offsets.

**Theory.** For classes a, b let s_ab(i) = log P(a ⏎ | prompt_i) − log P(b ⏎ | prompt_i), using terminated complete labels.
- A pure class-prior shift adds a constant c_ab to s_ab for every question. Every pairwise AUROC, and the Hand–Till multiclass AUC, is **exactly invariant** to such constants. Accuracy is not.
- So if the gain is a better threshold, it vanishes after optimal per-class offsets and leaves AUC unchanged. If it is better ordering of questions, it survives both.
- [FACT:arXiv:2102.09690] and [FACT:arXiv:2309.17249] model ICL label bias as exactly such an additive per-class prior.
- [FACT:arXiv:2305.19148] and [FACT:arXiv:2405.02743] document label bias in full-precision LLMs.

**Literature gap (checked this session).** An extended web search found no study of how quantization or mixed-precision allocation changes ICL label bias versus discrimination. [INFER] The gap appears open, and C-0008 (knapsack 0.789 > FP16 0.680) is the anomaly it would explain.

**2. What is measured**

*Score collection.*
- Terminated scores for **all 6** TREC-coarse labels, plus greedy output.
- Arms: FP16, `s0le` 5.155 / 5.762, knapsack 5.155 / 5.762 (intact comparators).
- Population P-main: **500 held-out TREC-coarse train-split questions**. They are excluded from their own prompt's demonstrations and from the test set, and come in 3 disjoint seeded draws of about 167. They are not verdict items, so no fresh test items are consumed (this interacts with Proposal 1).
- Population P-verdict: the 175 unique verdict questions × identity + 3 R17 maps.
- Step 0 (CPU) checks whether `save/rename` already holds all-label scores. [OBS:context/codex_rounds/R17_review_by_codex.md] The reviewed minimum stored only old-name and mapped-name odds.

*Primary.* R = (knapsack − `s0le` accuracy gap after per-arm, **cross-fitted** optimal per-class offsets) ÷ (raw gap), at 5.762. Offsets are fit on 5 folds of questions.

*Corroboration*
- ΔM, the Hand–Till AUC difference, which is offset-invariant.
- FP16's offset-corrected accuracy vs the knapsack's raw accuracy.
- On P-verdict: class-indexed offsets shared across maps vs name-indexed offsets. Do semantic or numeral priors remove more of the gap?
- Free-greedy vs constrained-argmax agreement, and invalid-label mass.
- Per-class predicted frequency and recall.

**3. Predictions**

| Measurement (5.762; 5.155 as replication) | H-offset (prior shift) | H-discrimination | H-null (gap does not replicate) |
|---|---|---|---|
| Raw gap on P-main | > 0 | > 0 | CI ∋ 0 |
| R | ≈ 0 (upper bound < 0.5) | ≈ 1 (lower bound > 0.5) | undefined |
| ΔM | CI ∋ 0, within ±0.02 | lower bound > 0 | ≈ 0 |
| FP16 after offsets vs knapsack raw | ≥ | < | — |
| Class- vs name-indexed offsets | class removes more (consistent with C-0013) | — | — |

**4. Smallest setup.** `tests/rename_probe.py` path, extended to all-label terminated scoring. The 6 labels are single digits, so each prompt needs about 6 one-token steps after the prefill. TREC fine is excluded here: 50 labels would cost about 4×.

**5. Known-answer checks**
- On FP16 scores, add a constant +1 nat to one class. Accuracy must change and M must stay equal to machine precision. Adding item-level noise must lower M.
- The identity-map gold score must reproduce the stored gold log-prob (rule from CHARTER §4: −6.06 vs −6.10 class tolerance).
- The constrained argmax must agree with the stored L40S R17 greedy label on ≥ 95 % of items.
- Smoke-test one item per arm under `no_grad` first (12-02 OOM lesson).

**6. Cost.** About 6,000 prompts × ~2 s ≈ 3.3 L40S-h. The cap is 5 GPU-h, which is under the 8 GPU-h limit. If Step 0 finds all-label scores already stored, the cost drops to about 1.4 h.

**7. Ledger consequences**
- **H-offset:** C-0020 is answered. Add an observation (suggest C-0023): the knapsack's TREC lead, about 59–70 % of the HELMET deficit, is a class-prior shift, and FP16 with the same offsets matches it. [INFER] FP16-fidelity readings cannot reward this by construction, and a benchmark-free metric should not try to. Next: S2, to restate the target-cell problem without it. This bears on the §8 kill-branch reasoning.
- **H-discrimination:** add an observation of above-FP16 in-context discrimination. Next: S3, for a mechanism hypothesis that is benchmark-free and derived from theory.
- **H-null:** the C-0008 gap is item-specific (a winner's curse from post-hoc cell selection). Weaken C-0008 and feed the result to C-0014.

---

## Proposal 3 (rank 3): Blinded entity-level RAG adjudication (0 GPU-h)

**1. Target.** C-0021.

**Nearest previous attempts**
- [OBS:context/codex_rounds/R18_review_by_codex.md] R18 review: 22 vs 15 discordant at 5.762, exact p = .324.
- [OBS:knowledge/graveyard.jsonl] G-0005 (answer-token scoring) and G-0017 (gold-answer NLL G).
- [FACT:arXiv:2109.05289] and [FACT:arXiv:2305.06984] show that alias coverage and lexical matching change measured QA correctness.

**2. What is measured**
- Population: all items at 5.155 and 5.762, on the 4 KILT tasks, where the normalized generated answers differ, including scorer ties.
- Two independent adjudicators (Claude, Codex) see the question, the gold alias list, any gold passage, and the two answers in random order labelled X / Y. They do not see the arm or the scorer result.
- Each answer is coded as: asserted entity, correct / incorrect, hedged multi-entity, abstention, incidental substring match.
- Report:
  - adjudicated paired net per task;
  - pooled net with exact McNemar / item bootstrap;
  - κ between adjudicators, with disagreements bounded both ways;
  - whether knapsack-only wins use a **non-first** alias. This would explain why its first-listed-gold log-prob is lower on all 4 tasks despite more correct generations.

**3. Predictions**

| Measurement | H21-A real factual edge | H21-B scorer artifact | H21-C noise |
|---|---|---|---|
| Adjudicated net vs scorer net (5.155: about +17 / 800) | ≈ equal, CI > 0 | shrinks or reverses | ≈ equal, CI ∋ 0 |
| Incidental / hedged share of knapsack wins | low | enriched | low |
| Non-first-alias share of knapsack wins | high | — | — |

[INFER] 5.762, with 37 discordant items, cannot resolve; 5.155 is the informative budget.

**5. Known-answer check.** Insert 20 seeded items into the blinded stream: gold vs clear wrong entity, and alias-equivalent pairs. Each adjudicator must score ≥ 19 / 20, and κ ≥ 0.8.

**6. Cost.** 0 GPU-h. A 1–3 A100-h alias-mass scoring follow-up runs only if adjudication resolves a difference.

**7. Ledger consequences**
- C-0021 is answered (suggest observation C-0024).
- **H21-B:** RAG drops out of the target-cell explanation.
- **H21-A:** first-listed-gold log-prob is shown to be an invalid RAG logit endpoint for all later diagnoses.
- Next stage: S2 in either case.

---

## Why the top proposal beats the others

- **P1 conditions everything else.** It costs 0 GPU-h. Its result decides whether any prospective positive or null result, including the §8 uniform-sample branch, can be interpreted at all. It is the only proposal whose outcome can force a blocking PI decision on the success test.
- **P2 is the most scientifically significant diagnostic.** It tests whether the largest single component of the target-budget loss is a label-prior shift that fidelity metrics can never see. That is why it outranks P3 despite costing 3–4 L40S-h.
- **P3 is free but weak.** It is already underpowered at 5.762, and RAG is a minor share of the knapsack's lead.

## Parking lot

- **C-0015.** A crossed AWQ-draw × allocation contrast.
- **C-0016.** A matched FP16 A100 verdict for flip balance, about 4 A100-h.
- **TREC fine / Banking77.** Extend P2 to these only if H-offset is supported on coarse.

```prereg
# Preregistration — E-TBD: Fresh-item inventory and joint §7 power audit
- Type: diagnostic
- Target claims: C-0014 (informs C-0011)
- Question: How many eligible fresh verdict items exist per family, and what effect at both targets vs both comparators can the §7 rule detect with 80% joint power?
## Hypotheses under test & predictions
| Hypothesis | If true | If false |
|---|---|---|
| H14-A adequate | >=200 fresh/family; delta80 <= 1.0; P(false loss | tie) <= 0.10 | one of the bounds missed |
| H14-B item-limited | <100 fresh items in >=1 family | all families >=100 |
| H14-C variance-limited | delta80 > 1.3 or P(false loss) > 0.25 | delta80 <= 1.3 and P <= 0.25 |
## Design
- Manipulated variable: none (audit); simulated true effect delta in {0,0.5,1.0,1.5,2.0}
- Controlled: macro weights, task-prompt cluster resampling with all arms/budgets jointly
- Strongest simple baseline: independence-assumption normal power using C-0001 SEs
- Data: stored item-level verdict outputs; HELMET/LongBench(-E) source files; dedup by normalized query text, 16K-feasible
- Seeds: 3 bootstrap seeds (identical decisions required)
- Known-answer: reproduce C-0001 CIs within ±0.05; planted +1.0 synthetic arm power within ±0.05 of analytic; 20 seeded used items all flagged
## Metrics
- Primary: per-family fresh count; delta80; P(>=1 significant loss at the 8 other budgets x 2 comparators | tie)
- Secondary: per-family paired SD per independent arm vs knapsack and vs grid; cross-budget rho
## Decision rule
| Outcome | Interpretation | Claim change | Next |
|---|---|---|---|
| A | §7 trial resolvable | C-0014 answered; add observation | S2/S3 |
| B or C | §7 test under-resolved as specified | C-0014 answered; add observation | blocking PI checkpoint (gate change), then S2 |
## Budget
- Max GPU-hours: 0 (CPU <= 2 h, cpu-max10)
- Max wall-clock: 1 day
```

```refs-jsonl
{"id":"arXiv:2102.09690","title":"Calibrate Before Use: Improving Few-Shot Performance of Language Models"}
{"id":"arXiv:2309.17249","title":"Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering"}
{"id":"arXiv:2305.19148","title":"Mitigating Label Biases for In-context Learning"}
{"id":"arXiv:2405.02743","title":"Beyond Performance: Quantifying and Mitigating Label Bias in LLMs"}
{"id":"arXiv:2109.05289","title":"What's in a Name? Answer Equivalence For Open-Domain Question Answering"}
{"id":"arXiv:2305.06984","title":"Evaluating Open-Domain Question Answering in the Era of Large Language Models"}
{"id":"arXiv:2411.00640","title":"Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations"}
{"id":"arXiv:2407.09141","title":"Accuracy is Not All You Need"}
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
```

Sources:
- [arXiv:2102.09690](https://arxiv.org/abs/2102.09690)
- [arXiv:2309.17249](https://arxiv.org/abs/2309.17249v2)
- [arXiv:2305.19148](https://arxiv.org/pdf/2305.19148)
- [arXiv:2405.02743](https://arxiv.org/html/2405.02743)
- [arXiv:2109.05289](https://arxiv.org/pdf/2109.05289)
- [arXiv:2305.06984](https://arxiv.org/abs/2305.06984v1)
- [arXiv:2411.00640](https://arxiv.org/abs/2411.00640v1)
- [arXiv:2407.09141](https://arxiv.org/html/2407.09141v1)
- [arXiv:2308.14508](https://arxiv.org/abs/2308.14508v2)