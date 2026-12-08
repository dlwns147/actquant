# T02 (Stage S1, diagnose): experiments to test whether the knapsack sorts TREC coarse questions better than FP16, or only shifts class preferences

## Summary
This thread owns C-0025: the hypothesis that compression allocation improves how well the model ranks TREC coarse questions within each pair of classes, compared with the unquantized FP16 model. I read the charter, the directives, the claims ledger, the graveyard and the R17 label-renaming record (R17 is the test where class names are swapped in the prompt).

The key observation is C-0008. On TREC coarse, the knapsack config scores 0.789 accuracy at both 5.155 and 5.762 GiB, against 0.680 for FP16. That is about 19 of 175 unique prompts [OBS:context/PROJECT_recent.md]. Three hypotheses explain this gain and are still open:
- **C-0024:** a constant class-preference offset per class pair.
- **C-0025:** better ordering within each class pair.
- **C-0026:** question-dependent log-odds changes that keep the ordering.

Only an experiment that scores all six class labels per prompt can tell them apart. A constant offset leaves pairwise AUROC unchanged by construction, so it can be separated from a real ordering gain [INFER]. I propose three experiments, all well under the 64 GPU-h per-experiment cap and about 22 GPU-h in total.

Confidence: high that the top proposal discriminates the three hypotheses. I cannot predict which one wins. TREC coarse has zero fresh clusters (E-0001 facts in directives), so everything below is **labelled diagnosis on verdict items**. None of it feeds calibration, metric design or selection.

**Coordination.** T01 owns C-0024 and needs the same measurement. Proposal 1 should run **once, shared by T01 and T02**, and not twice.

**Nearest previous attempts.** R17, the label-renaming probe, measured generated answers and old-vs-new name odds, not full 6-class scores [OBS:context/PROJECT_recent.md]. The Nov 12–13 prose-label NLL work was a *selector*, which is now closed [OBS:context/LEDGER.md]. Neither measured ordering within class pairs. G-0138 and G-0140 (part swaps and hybrids) are forbidden, and nothing below builds hybrids or knapsack-matched configs.

---

## Proposal 1 (top): 6-class label log-likelihood rescoring on the R17 TREC coarse prompts

**Target.** C-0025, plus C-0024 and C-0026 (owned by T01 and the parent question), and the parent question C-0020.

**What is measured.** For each prompt, each arm and each label map, the teacher-forced terminated log-likelihood of all six class names (the score of the whole name followed by its end marker). The prompts are the 175 unique TREC coarse prompts × 4 label maps (identity plus the 3 R17 fixed-point-free renamings), so 700 prompt–map pairs. From these scores:
- **Pairwise log-odds AUROC** for each class pair (i, j). Over questions whose gold label is i or j, compute the AUROC of log p(i) − log p(j). Average over pairs weighted by count, then over maps. The contrast is knapsack minus FP16. Any constant per-pair offset leaves this number unchanged.
- **Residual accuracy gap after offsets.** Fit per-class log-likelihood offsets for each arm with 5-fold cross-fitting, split by query cluster, and compare held-out accuracy.
- **κ_q (question-dependent shift ratio).** The variance of each question's log-odds change around the fitted pair offset, divided by the total change variance. Its noise floor is measured from FP16 rescored twice.
- **Query-cluster bootstrap** for all intervals, using the E-0001 fix of one shared clustering.

**Arms.** All are intact comparators: FP16, knapsack at 5.155 and 5.762, and s0le (our J-search pick, also referred to as the prose-search pick) at 5.155 and 5.762. FP16 runs twice for the noise floor.

**Predictions.**

| Readout (knapsack − FP16, 5.762, all four maps) | C-0024 (constant offset) | C-0025 (better ordering) | C-0026 (question-dependent, ordering kept) |
|---|---|---|---|
| Pairwise AUROC change | within ±0.02 | lower bound > 0, outside the margin | within ±0.02 |
| Held-out accuracy gap after cross-fitted offsets | within ±0.02 (closed) | stays positive | partly closed |
| κ_q upper bound | ≤ 0.10 | free | > 0.10 above the noise floor |
| Same direction at 5.155 and under renaming | yes (offset follows class) | yes | yes |

All three hypotheses differ on at least one row, so the experiment is informative. The margins are the ones already registered on C-0020, C-0024 and C-0025; none is new here.

s0le at 5.762 matches FP16's accuracy, so it acts as a control. It should show an AUROC change near 0 under every hypothesis. If s0le also shows a large AUROC change, the instrument is suspect.

**Smallest setup.** Reuse `tests/rename_probe.py` prompt construction with the maps rebuilt by `tests/analysis/rename_maps.py`. Write a new scoring-only script under `tests/rloop/` that does one 16K prefill per prompt and scores the 6 continuations from the cached prefix. Run on L40S, one job per arm, under `torch.no_grad`, and smoke-test it on one prompt first.

**Step 0 (0 GPU-h).** Check whether the stored R17 outputs under `save/rename` already contain full per-class scores. If they do, the readout costs CPU only. My expectation is that they hold only old-vs-new name odds, but this is unverified.

**Known-answer sanity checks.**
1. *Prompt hash.* The identity-map prompt hash reproduces the stored hash.
2. *Greedy vs constrained agreement.* The argmax over the 6 classes agrees with the stored greedy generation on at least 95 % of prompts. This is required before the generated gain can be attributed to these scores.
3. *Synthetic fixtures* on real FP16 scores:
   - F1: a constant per-pair offset added gives an AUROC change of exactly 0 and κ_q ≈ 0.
   - F2: an ordering-preserving, question-dependent monotone transform gives an AUROC change of 0 and κ_q > 0.10.
   - F3: a swap of labels across pairs is detected as an AUROC change.
4. *Noise floor.* FP16 rescored twice gives an AUROC change within ±0.005.

If any check fails, the outcome is inconclusive.

**Cost.** R17 took about 1.5 L40S-h per arm for 727 prompts × 4 maps with generation. TREC coarse is 175 of those prompts, and scoring needs no decoding. That gives about 0.5 h per arm × 6 runs ≈ **3 GPU-h**, budgeted at 5.

**Effect on the ledger.**
- **If the AUROC lower bound is above 0 at 5.762, with the same direction at 5.155 and under renaming:** C-0025 becomes supported (pending audit), and C-0024 and C-0026 are weakened for this task. This is the first observation that a compressed config *discriminates better* than its own teacher. It would show directly why any fidelity-to-FP16 metric cannot reward the gain. Next stage: S3, a theory of why compression error could act as a regularizer on class discrimination, which can lead to admissible benchmark-free metrics.
- **If the AUROC change is within ±0.02 and the offsets close the gap:** C-0025 is falsified and goes to the graveyard, and C-0024 is supported. Next stage: S3, on a label-prior mechanism. The project then also knows the TREC gain is a bias effect that no discrimination metric should chase.
- **If the AUROC change is within ±0.02 and κ_q > 0.10:** C-0026 is supported. Next stage: S1, on what drives the question-dependent shift.

---

## Proposal 2: replication on held-out TREC train-split questions (P-main)

**Target.** C-0025, and whether C-0008 replicates. The gain is about 19 prompts out of 175, so it could be specific to those items.

**What is measured.** The same 6-class scores, AUROC, offset gap and κ_q as Proposal 1. The questions are 500 TREC *train-split* questions, disjoint from the demonstrations and the verdict questions, each placed into the same demonstration context, with 4 maps. The arms are FP16, knapsack at 5.155 and 5.762, and s0le at 5.762.

**Predictions.**

| Readout | C-0025 is general | Gain specific to the verdict items, or noise | C-0024 (offset) |
|---|---|---|---|
| Accuracy gain, knapsack − FP16 | positive, similar size | about 0 | positive |
| AUROC change | lower bound > 0 | about 0 | about 0 |
| Gap after offsets | stays positive | about 0 | closes |

**Known-answer sanity check.** The same fixtures and FP16 repeat as Proposal 1. In addition, FP16 accuracy on P-main should be in the same range as on the verdict items. A large difference would point to a distribution shift.

**Cost.** About 4× the prompts of Proposal 1 and 4 arms, so about 8 GPU-h, budgeted at 12.

**Effect on the ledger.** P-main was registered as *replication only*, so it cannot overturn a verdict-item result on its own (C-0008 notes). If it replicates, C-0025 gains generality and the S3 theory gets a non-verdict testbed. If it does not replicate while Proposal 1 is positive, C-0025 is narrowed to the verdict items and flagged as possibly specific to those items.

---

## Proposal 3: resampling the demonstrations

**Target.** Whether the ordering gain under C-0025 is a property of the compressed model, or an interaction with one particular 16K demonstration context. The rival account is context-specific, covering both offsets and orderings tied to that context.

**What is measured.** The 175 verdict questions, identity map only, under 3 new demonstration sets drawn from TREC train (disjoint from all questions, with the same class balance and length). For each draw, measure the AUROC change and the gap after offsets, knapsack minus FP16, at 5.762 and 5.155.

**Predictions.**

| Readout | C-0025, a model property | Context interaction | C-0024 offset |
|---|---|---|---|
| Sign of the AUROC change across the 3 draws | positive in all 3 | changes sign | about 0 in all 3 |
| Offset size across draws | free | varies | varies (offsets depend on context) |

**Known-answer sanity check.** With the original demonstration set, the results must reproduce Proposal 1's identity-map numbers within the noise floor.

**Cost.** 3 draws × 3 arms × about 0.15 h ≈ **2 GPU-h**, budgeted at 3.

**Effect on the ledger.** Sign stability supports reading C-0025 as a property of the model. Sign flips move the explanation toward a context interaction, and S1 would continue.

---

## Why the top proposal beats the others
Proposal 1 is the only experiment that directly separates all three competing hypotheses (C-0024, C-0025 and C-0026). It costs about 3 GPU-h, or 0 if step 0 finds the scores already stored. One measurement also serves T01, so it saves a duplicate run.

Proposals 2 and 3 only matter once Proposal 1 shows a non-zero AUROC change. Under C-0024 or C-0026, both mostly repeat a null result. They should be queued conditionally, or launched in parallel only because GPUs are plentiful and they cost little (about 15 GPU-h at most combined).

None of these changes another thread's picture, with one exception. A supported C-0025 would show that the TREC coarse gain is a departure from FP16, not a matter of being closer to it. That would bear on every fidelity-based metric idea in the main thread.

## Parking lot
- If C-0025 is supported, test whether the same within-pair AUROC gain appears on Banking77 and Clinic150. Those tasks have fresh clusters, but this belongs to a later stage.