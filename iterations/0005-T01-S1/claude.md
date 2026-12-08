# T01 S1 Diagnose: does a constant class-preference offset explain the knapsack's TREC coarse gain over FP16?

**Summary.** This thread owns C-0024, the hypothesis that a per-class-pair constant shift in label preference accounts for the knapsack's TREC coarse accuracy gain over FP16 (0.789 vs 0.680 on L40S, identity label map, 175 unique prompts) [OBS:context/PROJECT_recent.md 12-02 10:57]. The competing hypotheses are C-0025 (better question ordering within a class pair) and C-0026 (question-dependent shifts that keep the ordering). I propose three diagnostics:

1. **Cross-fitted offset decomposition** on the archived R17 renaming-probe logits. It costs 0 GPU-hours if those logits hold all six coarse labels.
2. **Replication on fresh TREC train-split questions**, to check that the gain is real and not a selection effect.
3. **Content-free prior probe**, which tests the mechanism behind an offset.

I am confident that Proposal 1 separates the three hypotheses, because they predict different signs for two quantities that a constant offset cannot move (pairwise AUROC) or must zero (the residual after offset correction) [INFER]. I am less sure of one input. I don't yet know whether the R17 probe stored log-probs for all six labels or only the old-name and new-name candidates. The cheapest check is to read the output schema of `tests/rename_probe.py` (a 0-GPU-h file read).

This answer contains no methods, metrics or selectors. Every proposal is a diagnosis on intact, unchanged configurations. The knapsack appears only as a comparator, which CHARTER §3 allows under "diagnostics on existing intact configurations that explain why a baseline wins".

## Definitions used throughout

- **Arms.** FP16; knapsack pick at 5.155 GiB (`finals:7`) and 5.762 GiB (`finals:13`); s0le (our prose-fidelity J-search pick) at 5.155 (`s0le:3`) and 5.762 (`s0le:6`). All are archived intact configurations.
- **Label map.** One of the four R17 label assignments: the identity map plus three counterbalanced fixed-point-free renamings of the six TREC coarse label names.
- **Class-pair log-odds.** For a prompt q and classes (i, j), the log-odds is s_ij(q) = log p(label_i | q) − log p(label_j | q). Each label is scored as a terminated label string (the label followed by its end-of-answer token).
- **Pairwise AUROC.** Take the questions whose gold label is i or j. AUROC_ij is the probability that s_ij ranks a gold-i question above a gold-j question. Results are macro-averaged over pairs. A constant per-pair offset added to s_ij leaves AUROC_ij unchanged exactly. That is the property the test rests on.
- **Offset-corrected residual gap.** Fit a six-dimensional class-bias vector b on half the query clusters, choosing b to minimise cross-entropy of FP16 + b against the knapsack's own argmax decisions. Then measure the held-out accuracy of knapsack minus that of (FP16 + b). Swapping the halves gives cross-fitting.
- **κ_q (question-dependent shift ratio).** Δs_ij(q) is the knapsack-minus-FP16 change in log-odds for prompt q. κ_q = SD over q of [Δs_ij(q) − mean_q Δs_ij] divided by RMS of Δs_ij, pooled over pairs. A pure offset gives κ_q = 0.
- **Inference.** All intervals use a query-cluster bootstrap, clustered by normalised question hash (175 unique of 200 TREC coarse rows). Maps are analysed separately and then summarised, because C-0024 is stated "under each fixed label map".

## Proposal 1: cross-fitted offset decomposition on archived renaming logits

**Target.** C-0024 vs C-0025 vs C-0026, and through them question C-0020 (whether the TREC gain contains improved ordering).

**What is measured.** Per arm, per map and per budget, on the 175 TREC coarse clusters:

- (a) ΔAUROC, knapsack minus FP16, 90% CI;
- (b) the offset-corrected residual accuracy gap, 90% CI;
- (c) the upper bound of κ_q, compared with its noise floor;
- (d) as a ceiling check, the best cross-fitted offset applied to FP16 alone, i.e. how much of 0.680 → 0.789 any constant bias can buy FP16.

The same quantities are computed for s0le vs FP16 as a negative control. s0le's accuracy equals FP16's (0.680), so a large fitted offset there would mean the fit is absorbing noise.

**Predictions.** The margins (±0.02, κ ≤ 0.10) are the preregistered C-0020 equivalence margins and are not tuned here.

| Quantity | C-0024 (pure offset) | C-0025 (better ordering) | C-0026 (question-dependent, ordering kept) |
|---|---|---|---|
| ΔAUROC (knapsack − FP16) | within ±0.02 | lower bound > +0.02 | within ±0.02 |
| Residual gap after offset | within ±0.02 | > +0.02 | may be nonzero; decisions change without an ordering change |
| κ_q upper bound | ≤ 0.10 | any value | > 0.10 and above the noise floor |
| FP16 + best offset accuracy | about 0.79 | clearly below 0.789 | below 0.789 |
| Same across the 4 maps | yes, with map-specific b | yes | yes |

Every pair of hypotheses differs in at least one row, so the experiment is informative [INFER].

**Smallest setup.** CPU only, on the stored R17 outputs for FP16, `finals:7`, `finals:13`, `s0le:3` and `s0le:6` (TREC coarse, 175 prompts × 4 maps, L40S). Step 0 is to confirm the six-label scores are present. If only old-name and new-name candidates were stored, rescore all six terminated labels with the existing probe path under `no_grad`. That is 5 arms × about 0.5 L40S-h, roughly 3 GPU-h, after a one-item smoke test, as CHARTER §5 requires.

**Known-answer sanity checks.** These run before the real contrast, and any failure gives outcome I (inconclusive):

- Fixture F1: FP16 logits plus a synthetic constant per-class offset. The analysis must return ΔAUROC = 0, residual ≈ 0 and κ_q ≈ 0.
- Fixture F2: an ordering-preserving, question-dependent monotone transform. It must give ΔAUROC ≈ 0 and κ_q > 0.10.
- Fixture F3: a cross-label swap. It must give ΔAUROC < 0.
- The identity-map argmax must reproduce the archived accuracies (FP16 0.680, knapsack 0.789, s0le 5.762 0.680) and the stored prompt hashes.

**Cost.** 0 GPU-h, or about 3 L40S-h if rescoring is needed. Either way it is far below the 64 GPU-h cap.

**Ledger consequences and next stage.**

- **All C-0024 margins met at both budgets:** C-0024 becomes supported, C-0025 and C-0026 are refuted, and C-0020 is answered. Implication for the main thread [INFER]: the knapsack's TREC coarse lead, which carried about 59% of the HELMET deficit per Codex's earlier raw-output read [OBS:context/PROJECT_recent.md 12-01 15:15], would be an accidental prior shift rather than better task computation. That changes what a search metric should be asked to reward. Next: S2 in the main thread, with T02 closed.
- **ΔAUROC lower bound > +0.02:** C-0024 is refuted and C-0025 supported. T02 should take the result over.
- **ΔAUROC within margin and κ_q above the noise floor:** C-0026 is supported. The next step measures the κ_q noise floor properly (Proposal 2).
- **Unresolved intervals:** all three hypotheses stay hypothesized, and Proposal 2 supplies the power.

## Proposal 2: replication on fresh TREC train-split questions (P-main)

**Target.** This is a prerequisite for C-0024, C-0025 and C-0026. The 0.680 → 0.789 gain was observed on the same verdict items that motivated the hypotheses, so it may partly be selection or regression to the mean [INFER]. It also supplies the κ_q noise floor that C-0026 needs.

**What is measured.** Accuracy, ΔAUROC, the residual gap and κ_q on 500 TREC coarse train-split questions. Each question is asked with the same 16K demonstration context template, under the identity map and one renaming. FP16 is also re-scored twice to get a re-score noise floor for κ_q: once on A100 and once on L40S, as a cross-hardware check.

**Predictions.**

| Outcome | C-0024 | C-0025 | C-0026 | "Selection artifact" |
|---|---|---|---|---|
| Knapsack − FP16 accuracy on fresh questions | > 0, with offset b of the same sign as on verdict items | > 0 | > 0 | about 0 |
| Fitted b transfers verdict → fresh (closes the gap) | yes | no | partly | not applicable |

**Setup.** FP16, `finals:7`, `finals:13` and `s0le:6`, with 500 questions × 2 maps and six-label scoring. That is roughly 4 arms × 2.5 L40S-h plus 2 h of noise re-scores, about 12 GPU-h in total. Questions are deduplicated against every verdict and diagnostic manifest. This is diagnosis data only and never enters a metric.

**Sanity checks.** FP16 accuracy on the train split should land near the verdict-item FP16 accuracy (within the cluster CI). The two FP16 re-scores should agree on argmax for at least 99% of items.

**Consequences.**

- **Gain absent on fresh questions:** add a new claim, C-0035: "the knapsack's TREC coarse advantage over FP16 does not replicate on fresh train-split questions". C-0024, C-0025 and C-0026 move toward the graveyard because their premise fails. This also matters for C-0031 (the clustered-interval thread) and the main thread's verdict design.
- **Gain present:** the C-0024 decision from Proposal 1 is confirmed at full power.

## Proposal 3: content-free prior probe

**Target.** This tests the mechanism behind an offset if Proposal 1 finds one. A pure offset should be visible without any real question.

**What is measured.** Six-label log-probs when the query slot holds content-free inputs (for example "N/A", an empty string, or a random-token string), with the same 16K demonstrations. Five draws per map are used. From these we take the knapsack-minus-FP16 content-free prior shift, Δb_cf, a vector over the six classes. Calibrating each arm with its own content-free prior follows the contextual-calibration idea of Zhao et al. (listed in the ledger as arXiv:2102.09690, not re-verified in this session).

**Predictions.**

| Quantity | C-0024 | C-0025 | C-0026 |
|---|---|---|---|
| Correlation of Δb_cf with the Proposal 1 fitted b | high, sign-consistent across maps | not required | weak |
| Knapsack − FP16 gap after each arm subtracts its own content-free prior | about 0 | stays > 0 | ambiguous |

This proposal is mainly one-sided. A positive result strongly supports C-0024. A negative result does not refute C-0024, because an offset can depend on whether a real query is present. It therefore ranks below Proposals 1 and 2.

**Setup and sanity check.** FP16, `finals:7` and `finals:13`, with 4 maps × 5 content-free inputs. That is about 1.5 L40S-h, after a one-item smoke test. As a sanity check, under the identity map FP16's content-free prior should favour the labels FP16 over-predicts on real items (its confusion-matrix column sums).

**Consequences.** If correlated, C-0024 gains a mechanism: "the allocation shifts the demonstration-induced label prior". That is an observation the main thread could later turn into a benchmark-free theory, though no method is proposed here.

## Why the top proposal beats the others

Proposal 1 is the only one that directly discriminates all three competing hypotheses. Its decisive quantity, ΔAUROC, is invariant to a constant offset by construction, so the test is exact rather than model-based. It uses data that already exists, at 0 to 3 GPU-hours. Proposal 2 is the essential robustness check and the source of the κ_q noise floor, but at about 12 GPU-h it should run in parallel rather than first. Proposal 3 is cheap but one-sided, and only interpretable once Proposal 1 has fitted an offset.

**Recommendation.** Run Proposal 1 now, submit Proposal 2 concurrently since the queues are slow, and hold Proposal 3 until Proposal 1 reports.

## Parking lot

If C-0024 is supported, the main thread should ask whether the knapsack's other single-task wins (trec_fine +7.9 at 5.155, and samsum) are also prior shifts rather than computation gains. That question is out of T01's scope.