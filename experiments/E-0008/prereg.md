# Preregistration — TREC coarse six-class ordering diagnostic (C-0025)

**In plain words:** On TREC coarse, the compressed knapsack model answers 0.789 of 175 archived questions correctly, against 0.680 for the full-precision FP16 model. We score all six answer labels for every question to test three accounts of that gap. Either the compressed model separates question classes better, or it shifts a constant preference toward some labels, or it changes scores question by question without changing their order. The result tells the main thread whether this gain is something a fidelity-to-FP16 metric could ever reward.

- Type: discriminative
- Target claims: C-0025 (primary); C-0024 and C-0026 (scores shared, with thread T01 deciding C-0024); parent question C-0020
- Question: Relative to FP16, does the knapsack improve the average within-class-pair ordering of the 175 archived TREC coarse questions across four fixed label maps?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0025: better within-pair ordering | At 5.762 GiB the 95% lower bound of the AUROC change is above 0 and the 90% interval is not inside ±0.02; point estimates are positive at 5.155 GiB and for the renamed-map mean | 90% interval inside ±0.02, or 95% upper bound ≤ 0 |
| C-0024: constant per-pair offset | AUROC change inside ±0.02; reversal test negative; 95% upper bound of κ_q − κ_noise ≤ 0.10; held-out residual gap 90% interval inside ±0.02 | Any of these fails with a resolved interval |
| C-0026: order-preserving, question-dependent shift | AUROC change inside ±0.02; reversal test negative; 95% lower bound of κ_q − κ_noise > 0.10 | Reversal test positive, or 95% upper bound of κ_q − κ_noise ≤ 0.10 |

The reversal test is a single test: it is positive if the 95% lower bound of [R(knapsack vs FP16 pass 1) − R_noise] exceeds 0.02. Here R is the fraction of cross-class comparisons that are corrected plus spoiled, and R_noise is the largest R among the three pairs of FP16 reference passes.

## Design
- Manipulated variable: arm. The arms are FP16, the intact knapsack at 5.155 and 5.762 GiB, and s0le (the prose-search pick) at 5.155 and 5.762 GiB.
- Controlled variables:
  - the 175 unique TREC coarse prompts, built by `tests/rename_probe.py`;
  - the 4 maps (identity plus 3 R17 fixed-point-free renamings), rebuilt by `tests/analysis/rename_maps.py`;
  - the original demonstration order;
  - the 16K context;
  - L40S hardware;
  - `torch.no_grad`.
- Strongest simple baseline: FP16 pass 1.
- Model / data: Qwen3-8B, the archived TREC coarse verdict questions only. This is a labelled diagnosis, not selection.
- Seeds: three FP16 reference passes that differ deliberately:
  - pass 1 is the standard run;
  - pass 2 runs on the same node with a different batch composition and prefix-cache setting;
  - pass 3 runs on a different L40S node.

  The bootstrap uses 10,000 resamples with a fixed seed.
- Archive step (0 GPU-hours, checked separately for each conclusion):
  - (a) The ordering contrast needs all six terminated label scores for FP16, the knapsack at both budgets and s0le at both budgets, under all 4 maps, with matching prompt hashes.
  - (b) Numerical variability needs three aligned FP16 passes.
  - (c) Generation agreement needs stored greedy outputs whose stopping convention matches the scorer's terminator.

  Run only the passes that are missing. If (a) is complete but (b) is missing, run the FP16 passes before any mechanism decision. If only (c) is missing or mismatched, the ordering result stands but nothing is attributed to generated accuracy until matching greedy outputs are regenerated.
- Known-answer / sanity tests (any failure makes the outcome I, inconclusive):
  1. The identity-map prompt hash reproduces the stored R17 hash.
  2. End-to-end tokenization: for one question, a token-by-token recomputation matches the scorer to 1e-3 nats and includes the final label token and the terminator.
  3. Fixture F1: adding a constant to every pair score leaves AUROC change = 0, reversals = 0 and κ_q = 0.
  4. Fixture F2: the strictly increasing nonlinear map ℓ′ = 1.5ℓ + 0.2ℓ³/s², where s is the standard deviation of FP16 ℓ within the pair, gives AUROC change = 0, reversals = 0 and κ_q ≥ 0.25. The bound holds because cov(ℓ, ℓ³) ≥ 0, so the residual variance is at least 0.25·V_ref.
  5. Fixture F3: with scores {3, 1} for class a and {2, 0} for class b, AUROC = 3/4. Exchanging the middle scores corrects exactly one comparison and gives AUROC = 1.
  6. Smoke test on one question before any submission, timed to fix the GPU-hour estimate.

## Metrics
- Primary: the pairwise log-odds AUROC change, knapsack minus FP16 pass 1, at 5.762 GiB, with equal weights over 15 pairs × 4 maps. Both its 95% and 90% bootstrap intervals are reported (within-gold-class query-cluster resampling, carrying every arm, budget, map and pass with each question).
- Secondary:
  - the same quantity at 5.155 GiB and for s0le;
  - the comparison-count-weighted (n_a·n_b) average;
  - every pair × map value at both budgets;
  - whether the 90% lower bound exceeds 0.02;
  - corrected, spoiled and reversal fractions;
  - κ_q and κ_noise;
  - the held-out residual accuracy gap, computed for T01;
  - greedy generated accuracy, valid wrong labels and invalid outputs;
  - the class identities of corrected and spoiled generations;
  - the per-arm, per-map greedy-versus-argmax agreement, with a 95% gate for attribution only.

## Decision rule (outcome → next action)
Rows are evaluated in order, and the first match applies.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| I: any sanity test fails | Instrument not trusted | none | S1 (fix and rerun) |
| S: 95% LB > 0 at 5.762, 90% interval not inside ±0.02, positive point estimates at 5.155 and for the renamed-map mean | Knapsack improves average within-pair ordering on this panel | C-0025 → supported after audit (note whether gain > 0.02 is established); C-0024 and C-0026 weakened for TREC coarse | S3 (theory of why compression can improve discrimination); queue shortlist items 2 and 3 |
| E-cancel: 90% interval inside ±0.02 and reversal test positive | Average equivalent, but compression reorders many comparisons that cancel out | C-0025 → refuted for the average on this panel (pair-specific gains still possible); both strict offset and order-preserving accounts contradicted for the affected comparisons | S1 (diagnose which pairs reverse) |
| E-shift: 90% interval inside ±0.02, reversal test negative, 95% LB of κ_q − κ_noise > 0.10 | Order kept, but scores change question by question | C-0025 → refuted for the average; C-0026 consistent (evidence passed to its owner) | S3 (mechanism of the shift) |
| E-offset: 90% interval inside ±0.02, reversal test negative, 95% UB of κ_q − κ_noise ≤ 0.10 | Constant-offset-like change | C-0025 → refuted for the average; residual gap and κ_q handed to T01 for C-0024 | T01 decides; T02 closes |
| E-open: 90% interval inside ±0.02, other tests unresolved | Average equivalent; mechanism unresolved | C-0025 → refuted for the average; C-0024 and C-0026 unchanged | S1 |
| N: 95% UB ≤ 0 at 5.762 | Compression does not improve ordering | C-0025 → refuted after audit | close T02 |
| I: none of the above | Insufficient precision or contradictory directions | C-0025 stays hypothesized; report limiting pairs and interval widths | S1 |

## Budget
- Max GPU-hours: 10 L40S GPU-hours (7 scoring runs at about 0.5 h each, plus optional matched greedy regeneration and the smoke test). Abort and re-plan if the smoke test implies more than 10.
- Max wall-clock: 48 h, including queue time.

## Pseudocode
```
check_archive()  -> coverage flags (a) ordering, (b) 3 FP16 passes, (c) greedy outputs w/ matching terminator
smoke_test(one question, L40S); assert token-level recompute matches; time it
for arm in missing_runs: scores[arm] = score_6_labels(175 prompts x 4 maps)  # one 16K prefill, 6 continuations
assert prompt_hash(identity) == stored; run fixtures F1, F2 (kappa>=0.25), F3 (0.75 -> 1.0)
for pair in 15, map in 4: ell = s[a]-s[b]; AUROC, corrected, spoiled per arm vs FP16 pass1
R_noise = max R over FP16 pass pairs; kappa_noise = max kappa over FP16 pass pairs
kappa = sum V_res / sum V_ref  (V_ref = var of FP16 ell within pair)
offsets: per arm/budget/map, 6 bias terms, 5-fold by E-0001 clusters -> held-out residual gap
bootstrap 10000: resample clusters within gold class, carry all arms/budgets/maps/passes
apply decision table in order; report every pair x map x budget and the generated-output tables
```
