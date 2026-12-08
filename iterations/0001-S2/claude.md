# S2 problem discovery, iteration 1 (lens: boundary exploration)

I propose no methods below. Every problem names its nearest previous attempt (directive 12-02) and states the graveyard status.

## What the boundary lens turned up

The project has tested about 100 metrics along one axis: which reading of quantization error tracks the verdict. At the extremes of four other axes, the problem itself changes character:

- **the verdict's resolving power** (items per task, and fresh items);
- **the quantization realization** at a fixed allocation;
- **the fidelity ceiling** (FP16 as the upper bound);
- **context length** relative to the model's native training window.

None of these extremes has been measured. Three of them can be checked for ≤ 8 GPU-h.

---

## P1 (proposed C-0014). The charter's success test is set at about 2.5× the largest selection headroom ever observed, and three of its eight families have no fresh items

**kind:** problem

**1. Statement.** At the current verdict size, a new procedure meets §7 only if it beats the knapsack by about 1.1–1.2 macro points at each target budget. That is about 2.1–2.2 points over s0le, while the largest observed held-out headroom over s0le is 0.86.

**2. Evidence**
- Paired 95 % CIs for knapsack − s0le are [+0.11, +1.60] at 5.155 and [+0.38, +1.75] at 5.762. This gives a per-budget SE of about 0.38 and 0.35. [OBS: C-0001]
- The project's planning threshold of "80 % power at 0.51 points" rests on SE 0.183. That SE was computed "grouping repeated appearances of a task–prompt pair **across budgets**". [OBS: context/codex_rounds/R9_codex.md:25]
  - 0.183 × 2 ≈ 0.37 matches the per-budget SE. So the 0.51 figure is very probably a pooled-over-four-budgets number. [INFER]
  - §7 instead requires a separate positive lower bound at 5.155 **and** 5.762.
- Required true lead over the knapsack, per budget, at about 80 % joint power: SE × (1.96 + 1.25) = **1.22 at 5.155** and **1.12 at 5.762**. [INFER]
  - Added to the knapsack's own lead, that is +2.09 and +2.18 over s0le.
  - Observed headroom over s0le is only +0.86, held-out best-of-panel, and that panel includes the knapsack. [OBS: R9]
  - The oracle over the five independent arms is −1.01 / −0.92 behind the knapsack. [OBS: C-0003]
- Suppose a procedure truly ties the knapsack at the other 8 budgets. It still shows at least one "significant loss" with probability 1 − 0.975⁸ ≈ **0.18**. [INFER]
- §7 requires fresh verdict items. The LongBench-16K part is "already full-size and is reused". [OBS: PROJECT_recent 12-01 10:38]
  - So 3 of the 8 families have no fresh items under the current definition. [INFER]
  - LongBench is a fixed 21-dataset release. [FACT: arXiv:2308.14508] Its per-task counts are not verified here.
- Benchmark variance is rarely quantified, yet it decides which differences are meaningful. [FACT: arXiv:2406.10229, arXiv:2508.13144]

**3. Why it matters.** This is a falsifiability question. If no attainable effect can pass the test, "no method succeeded" is uninformative, and the 60 %-budget kill criterion would fire on an underpowered design, not on evidence.

**4. Fundamental or engineering.** Engineering (sample size), but it bounds everything else.
- Detecting a 0.5-point lead over the knapsack at 80 % joint power needs about 5–6× the items. [INFER]
- At about 3–4 A100-h per config verdict, that is roughly 16–26 A100-h per config. Three arms × two budgets would use most of the 150 GPU-h. [INFER from ledger costs]

**5. Closest work.**
- In-project: the R9 power estimate, the 11-23 to 11-26 verdict-power rows, and the P1 process audit. None sized the *charter's* per-budget, prospective, fresh-item test.
- External: arXiv:2608.15046 argues for paired equivalence tests with declared margins in compression claims. It does not address this design.

**6. What would make it a non-problem.**
- The 0.183 SE is in fact per-budget (then C-0001's CIs are mis-computed), or
- fresh LongBench-format items exist (for example the LongBench-E subsets, provided they do not overlap).

**7. Cheapest check: 0 GPU-h (CPU).**
- Recompute the per-budget paired SE from the stored per-item rows (`m_helmet200_a100`, `m_lb16k_a100`) with the R9 script.
- Count the HELMET items per task not used in any stored run, and check LongBench-E for overlap.
- Report the MDE of the §7 test per budget.
- Result: P1 is real if the per-budget MDE is > 0.86.

---

## P2 (proposed C-0015). Is the verdict at ≥ 5.155 GiB set by the *allocation*, or largely by the quantization *realization*?

**kind:** question

**1. Statement.** Every config in the project shares one AWQ calibration draw. So realization variance at a fixed allocation has never been measured, and it may be as large as the allocation effects all metrics try to rank.

**2. Evidence**
- AWQ calibration is fixed (pileval, shuffle seed 42, 128 × 512) and cached per W arch. [OBS: `search/quant/awq.py:42-51`] KIVI and ThinK are deterministic given the input. So the only realization axis is the AWQ weight draw. [INFER]
- From 5.155 up, between-config variance is only 1.2–2× paired item noise. [OBS: R8 outcome_rank]
- Maximally separated J-tied configs differed by 1.10 macro, against 1.08 for random pairs. [OBS: ledger B, MAD 11-28/29]
- Random head-level K splits at equal mean bits spanned 0.62 / 0.57 macro. [OBS: ledger B, 11-30]
- An arm 0.001 ln J from the minimum lost 2.54 macro (sgap, 4.548). [OBS: ledger B, R7]
- s0le's trec_coarse is non-monotone in budget: 72.6 / 74.9 / 78.3 / 69.1. [OBS: PROJECT_recent 12-01 13:28]
- External:
  - Changing only the calibration draw reversed the GPTQ-versus-AWQ ordering in 5 of 8 preregistered cells, with churn about 5× the net accuracy delta. [FACT: arXiv:2608.15046, abstract only]
  - Calibration data caused substantial downstream variation. [FACT: arXiv:2311.09755]
  - Counter-evidence: modern models are robust to the calibration set. [FACT: arXiv:2405.20835]
  - Flips are large at equal accuracy, and Gaussian weight noise reproduces them. [FACT: arXiv:2407.09141]

**3. Why it matters.** It would bound identifiability. If the realization SD of the macro is comparable to the knapsack's +0.87 / +1.06 lead:
- no allocation-level metric or search can win reliably;
- the ~100 failures would have a common explanation, not 100 separate ones; [SPEC]
- the knapsack's lead would be partly one draw from a distribution, which also matters for C-0011.

**4. Fundamental or engineering.** Fundamental. It asks whether the allocation → verdict map is a function at the resolution of the targets.

**5. Closest work.**
- In-project: MAD, head-granular K random splits, and the optimizer's-curse rows. All of them varied the *allocation* or the *documents*, never the realization at a fixed allocation, so this is not a graveyard repeat.
- External: arXiv:2608.15046 measures seed effects on method ordering for uniform 4-bit models. It does not cover mixed-precision allocation, KV and pruning, or long context.

**6. What would make it a non-problem.** At 5.762, the realization SD of the macro is ≤ about 0.2, and realization changes in TREC accuracy are ≪ the 9.7-point trec_coarse gap.

**7. Cheapest experiment: 2 L40S-h, then ≤ 6 A100-h only if stage A is positive.** This uses only s0le's own allocation; no knapsack part is involved.
- **Stage A (L40S, about 2 GPU-h).**
  - Rebuild AWQ for s0le rows 3 and 6 (5.155 / 5.762) with shuffle seeds 43 and 44. Smoke-test one item first.
  - Measure J on the 16 documents, the teacher-forced gold-span lp on HELMET ICL and json_kv (`helmet_logit_probe.py`), and TREC coarse/fine generation (the `rename_probe` identity map; comparisons within L40S only).
  - Go to stage B if the realization range of the TREC mean is ≥ 50 % of the knapsack − s0le gap at the same budget.
- **Stage B (A100, about 6 GPU-h).** Full HELMET-200 + LB16K for the two 5.762 realizations. Separate realization variance from item variance, as in arXiv:2608.15046.

---

## P3 (proposed C-0016). Where does the fidelity regime end? Above some budget, quantized configs look like *different models of similar quality*, not degraded ones

**kind:** question

**1. Statement.** Below some budget b*, disagreements with FP16 are mostly quantization losses, so fidelity tracks task score. Above b*, wins and losses against FP16 may become symmetric. If so, no FP16-referenced reading can rank configs there, by construction.

**2. Evidence**
- The knapsack beats FP16 on TREC coarse (0.789 vs 0.680). s0le equals FP16 at 5.762 but is −6 on TREC fine. [OBS: C-0008, C-0013]
- Fidelity readings succeed in the gross-damage regime:
  - all 7 pairs at 4.548 were right for both C2 and J; [OBS: PROJECT_recent 12-01 20:49]
  - D_zero reaches 0.92 at 4.548 but only 0.27–0.41 at higher budgets. [OBS: ledger A row 106]
  - At 4.548, low-margin tokens carry the signal; at mid budgets, confident tokens do. [OBS: PROJECT_recent 12-02 04:10]
- Counter-evidence: J reaches 0.88 at 5.357, so the regime is not monotone in budget. [OBS: C-0002 context]
- Crossed-context M scored quantized configs above FP16. [OBS: ledger A row 98] (That is another reference-free inversion.)
- I found a NeurIPS 2026 listing that reports exactly this two-regime asymmetry above the accuracy plateau ("Same Score, Different Model", neurips.cc/virtual/2026/160501). No arXiv or DOI id was found, so it is **not** used as a [FACT] or a ref.
- No stored Qwen3 FP16 HELMET-200/LB16K verdict was found; the only FP16 Qwen3 file is `save/rename/Qwen3-8B_fp16.jsonl`. [OBS: glob of `save/*/*Qwen3-8B*fp16*`; unverified that it does not exist under another name]

**3. Why it matters.** The charter forbids J variants, but every remaining fidelity-to-FP16 reading inherits the same ceiling. Finding b* would show where in the budget range a benchmark-free metric must use a reference other than FP16, and where FP16 fidelity is still the right target.

**4. Fundamental or engineering.** Fundamental. It concerns what the right reference object is.

**5. Closest work.**
- In-project: Nov 12–13 "prose label NLL to explain above-teacher gains" (closed as a metric; it did not map the regime) and R17 (TREC only).
- External: arXiv:2607.08734 shows decision-level divergence at preserved accuracy, but only for uniform schemes, with no regime boundary over a mixed-precision budget axis.

**6. What would make it a non-problem.** The win/loss asymmetry against FP16 stays clearly positive at every budget, for most tasks. Then damage is directional everywhere, and the failure of fidelity metrics lies elsewhere.

**7. Cheapest experiment: about 4 A100-h.**
- Run one FP16 verdict (HELMET-200 + LB16K, A100) after a CPU search confirms none is stored.
- On CPU, for each of the 40 stored panel configs, task and budget, compute A = (n_loss − n_win) / (n_loss + n_win) against FP16, with item-bootstrap CIs.
- Report the budget at which A's CI includes 0, and whether each metric's per-budget concordance tracks A.

---

## P4 (proposed C-0017). Do config orderings at 16K survive past the model's native context boundary?

**kind:** question

**1. Statement.** The charter wants one procedure for 1K–1M tokens. That only makes sense if within-budget config orderings persist across length. Qwen3 is trained natively to 32,768 tokens and Llama is not, and the two models' length trends have opposite signs.

**2. Evidence**
- 16K picks minus knapsack: Llama +1.29 / +2.77 / +3.17 at 16 / 32 / 64K; Qwen3 −0.82 / −1.84 at 16 / 32K, with recall going from +4 to −32. [OBS: C-0010]
- Qwen3's held-out J concordance at 32K was 0.327. [OBS: ledger A row 11]
- Qwen3's long-context stage extends training context from 4,096 to 32,768. [FACT: arXiv:2505.09388] Llama-3.1's 128K native window is an unverified recollection.
- 4-bit losses grow with input length and differ by model. [FACT: arXiv:2505.20276]

**3. Why it matters.** If orderings reverse across length, a length-free metric is impossible in principle, and the 16K verdict is the wrong target for a 1K–1M procedure.

**4. Fundamental or engineering.** Fundamental if reversals happen at a native-context boundary. Otherwise this is a scale shift (engineering).

**5. Closest work.**
- In-project: the Nov 20–22 length transfer, which compared picks only, two arms per budget, and the Nov 4 length law (3/6). J16K / deployment-length loss is in the graveyard as a metric (G-0002, G-0025). This is a question about the target, not a metric.
- External: arXiv:2505.20276 uses uniform quantization, not allocations, and does not report rank persistence.

**6. What would make it a non-problem.** Rank correlation of configs between 16K and 32K is close to the split-half reliability within one length.

**7. Cheapest experiment: 0 GPU-h, then about 6 A100-h.**
- First, re-read the stored 16/32/64K outputs on CPU: per family and item, check whether the items that flip at 16K are the ones that flip at 32K.
- Then score the five knapsack-independent arms (s0le, rjsd, sgap, genome, cpf) at 5.155 / 5.762 on HELMET at 32K, and compare their rank correlation with 16K against split-half reliability.

---

## P5 (proposed C-0018). Is the J-argmin at the target budgets converged, or one draw from a J-flat region?

**kind:** question

**1. Statement.** The picks at the target budgets arrived in rounds 149–174. Whether these late incumbents moved far in allocation for sub-noise J gains has not been measured.

**2. Evidence**
- 162 of 200 batches improved no budget. [OBS: C-0009]
- At the 0.02 ln-J noise floor, the search needed until round 169 on Qwen3. [OBS: ledger B, 11-30]

**3. Why it matters.** If yes, the pick's allocation within the J-indifference set is set by search noise. Together with P2, this would show how much allocation variation J cannot see.

**4. Fundamental or engineering.** Mostly engineering.

**5. Closest work.** The optimizer's-curse rows (closed three times) and the Rashomon / J-band rows. Those tested held-out J shrinkage or selection inside the band. None measured the *trajectory* of the incumbent's allocation.

**6. What would make it a non-problem.** Late incumbent changes are < 0.1 SD in allocation, with the scale set by the in-band archive and **not** by the knapsack.

**7. Cheapest check: 0 GPU-h.** Replay the incumbent trajectories from `iter_200.stats`.

---

## P6 (proposed C-0019). Below about 4.7 GiB the failure mode switches from wrong answers to generation collapse

**kind:** observation

**1. Statement.** At the low end of the budget range, failures become free-running collapse (placeholder, repeat and empty outputs), which teacher-forced metrics cannot see.

**2. Evidence**
- Knapsack-side losses at 4.548: placeholder 58, repeat 32, empty 15, against 10 / 14 / 0 on the s0le side. [OBS: PROJECT_recent 12-01 22:05]
- Llama losses of −5.27, −7.19 and −7.76 at 4.347, 4.527 and 4.706 (JPRE). [OBS: G-0042]

**3. Nearest closed rows.** Format-failure correlation with early attention bits was −0.04 (closed), and the free-running metric family was closed (G-0056 to G-0058).

**4. Why it ranks low.** The value is in locating the onset budget per model. It overlaps closed rows and mostly concerns the knapsack's own failures.

**5. Cheapest check: 0 GPU-h.** Output-type counts per budget for all stored arms.

---

## Ranking: (significance × P(real)) / cost

| Rank | Problem | Significance | P(real) | Cost |
|---|---|---|---|---|
| 1 | P1, verdict power and fresh items | high | about 0.9 | 0 GPU-h |
| 2 | P2, realization floor | very high | about 0.4–0.5 | 2 h, then ≤ 6 h |
| 3 | P3, fidelity-regime boundary | high | about 0.5 | about 4 h |
| 4 | P4, length rank persistence | high | about 0.5 | 0 h, then 6 h |
| 5 | P5, search convergence | moderate | about 0.4 | 0 h |
| 6 | P6, low-budget collapse | low | — | 0 h |

- **P1 first:** it costs nothing and decides whether any GPU spend can pass §7. If the per-budget MDE is above 0.86, the PI needs to resize the verdict or redefine "fresh items" before any trial. That is a process or budget change, so it is a blocking checkpoint.
- **P2 second:** it has the highest significance of any item. It is the one hypothesis that would explain the about 100 failures through one identifiability limit, and its first stage is cheap.
- **P3 third:** it is complementary to P2. P2 asks about the variance of the allocation → verdict map; P3 asks about the bias of the FP16 reference.
- **P4:** important for the 1K–1M requirement, but its zero-GPU stage only has two arms.
- **P5 and P6:** cheap descriptive checks that only sharpen the others.

## Parking lot (out of scope or methods)
- If P2 holds, the AWQ calibration draw becomes a search axis. That is a method and is not proposed here.
- arXiv:2608.15046's equivalence-margin framework could replace the "no significant loss" clause in §7. That is a process change for the PI.

## References located in this session
- arXiv:2407.09141, *Accuracy is Not All You Need*
- arXiv:2311.09755, *On the Impact of Calibration Data in Post-training Quantization and Pruning*
- arXiv:2405.20835, *Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs*
- arXiv:2608.15046, *Certifying Compressed Language Models: An Audit and a Statistical Toolkit* (abstract only)
- arXiv:2406.10229, *Quantifying Variance in Evaluation Benchmarks*
- arXiv:2508.13144, *Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation*
- arXiv:2505.20276, *Does quantization affect models' performance on long-context tasks?*
- arXiv:2505.09388, *Qwen3 Technical Report*
- arXiv:2410.02694, *HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly*
- arXiv:2308.14508, *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*
- arXiv:2607.08734, *The Illusion of Equivalency: Statistical Characterization of Quantization Effects in LLMs*
- arXiv:2502.04420, *KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference*
- arXiv:2407.21018, *ThinK: Thinner Key Cache by Query-Driven Pruning*

Two NeurIPS 2026 listings were found without arXiv ids ("Same Score, Different Model…" and "A First-Order Theory of Decision Flips Under Post-Training Quantization"). They are not cited as evidence.

Sources: [2407.09141](https://arxiv.org/abs/2407.09141) · [2311.09755](https://arxiv.org/abs/2311.09755v1) · [2405.20835](https://arxiv.org/abs/2405.20835v1) · [2608.15046](https://arxiv.org/pdf/2608.15046) · [2406.10229](https://arxiv.org/abs/2406.10229) · [2508.13144](https://arxiv.org/abs/2508.13144) · [2505.20276](https://arxiv.org/abs/2505.20276) · [2505.09388](https://arxiv.org/abs/2505.09388) · [2410.02694](https://arxiv.org/abs/2410.02694v1) · [2308.14508](https://arxiv.org/abs/2308.14508v2) · [2607.08734](https://arxiv.org/abs/2607.08734) · [2502.04420](https://arxiv.org/abs/2502.04420v1) · [2407.21018](https://arxiv.org/abs/2407.21018) · [NeurIPS 2026 listing 160501](https://neurips.cc/virtual/2026/160501) · [NeurIPS 2026 listing 156960](https://neurips.cc/virtual/2026/156960)