# Preregistration — Held-out class offsets on archived TREC coarse questions

**In plain words.** Estimate how much the unchanged knapsack comparator favors each of six labels relative to the 16-bit floating-point reference (FP16). Apply those preferences to different questions and test whether they explain both the scores and the observed accuracy advantage. A constant preference can change the winning answer while preserving the ordering of questions. [INFER]

- **Type:** Discriminative diagnostic.
- **Target claims:** C-0024 (constant class preferences explain the gain), C-0025 (improved within-pair question ordering), and C-0026 (question-dependent shifts preserve ordering). These address C-0020 (whether the archived TREC coarse gain contains improved discrimination). [OBS:knowledge/claims.jsonl]
- **Question:** Does one fixed six-class preference vector per budget and label map account for the knapsack’s gain on held-out archived questions? [INFER]

## Hypotheses under test & predictions

| Hypothesis | Predicted outcome if true | Evidence against it |
|---|---|---|
| C-0024, constant preferences | In every required cell, the paired 90% intervals for ordering change and residual accuracy lie within ±0.02 in their respective units, and the upper bound on the question-dependent fraction is at most 0.10. [OBS:knowledge/claims.jsonl] | A resolved breach of any margin contradicts offset sufficiency in that cell. [INFER] |
| C-0025, improved ordering | The ordering-change lower bound is positive at 5.762 GiB, with the same direction at 5.155 GiB and under renaming. [OBS:knowledge/claims.jsonl] | An upper bound at or below zero in the primary contrast contradicts improvement. A small positive effect may also meet the ledger’s equivalence criterion. [OBS:knowledge/claims.jsonl] |
| C-0026, question-dependent shifts with preserved ordering | Ordering changes lie within ±0.02, paired ranks are preserved within rescore resolution, and the lower bound on question dependence exceeds 0.10 above noise. Accuracy can still match. [OBS:knowledge/claims.jsonl] [INFER] | A resolved ordering change outside the margin, genuine rank reversals, or a question-dependence upper bound at or below 0.10 challenges the corresponding prediction. [INFER] |

## Design

- **Manipulated variable.** Compare intact FP16 with the unchanged knapsack at 5.155 GiB (`finals:7`) and 5.762 GiB (`finals:13`). Analyze the corresponding `s0le:3` and `s0le:6` compressed arms as descriptive comparisons. [OBS:candidates/A.md]
- **Controls and data.** Use Qwen3-8B, the archived 16K demonstration contexts, 175 unique questions from 200 verdict rows, and the original map plus three fixed renamings. Match prompt hashes, demonstrations, decoding settings, labels, terminators, and hardware within each contrast. Retain archived row weights when reproducing archived generated accuracy. Use one contribution per underlying question in the diagnostic and disclose any difference from the archived weighting. [OBS:context/PROJECT_recent.md] [INFER]
- **Strongest simple baseline.** Compare raw FP16 and held-out offset-adjusted FP16 with the same knapsack. Report the gold-label accuracy ceiling from an optimally chosen class offset separately, identifying any bound that is only approximate. [INFER]
- **Seeds.** The archive contains one fixed model per arm. Use deterministic two-fold question-level splits with three prespecified analysis seeds (17, 29, 43). Seed 17 defines the primary split. Report sensitivity to the other two without counting them as independent model runs. [INFER]
- **Availability gate.** Inspect the archived R17 records for generated tokens and six complete teacher-forced label scores, including the terminator. Gold-label or old/new-name scores alone are insufficient. Verify row alignment before computing discordances. Recover only missing compatible records, after a one-item smoke test. Reuse the FP16 pass across budgets. [INFER]
- **Known answers.** Adding a planted class vector must recover its pairwise differences, zero held-out score and accuracy residuals, and unchanged ordering. Doubling scores on a balanced fixture with varying, zero-mean pairwise margins must preserve all ranks and winners while producing a question-dependent fraction above 0.10. Reversing two oppositely labelled examples in a perfectly separated binary fixture must lower area under the receiver operating characteristic curve (AUROC) from 1 to 0. Check the archived original-map generated accuracies against 68.0% for FP16, 78.9% for both knapsacks, and 68.0% for the higher-budget `s0le` arm. A failed fixture or unresolved alignment failure gives an inconclusive result. [OBS:context/PROJECT_recent.md] [INFER]

## Metrics

1. **Held-out residual accuracy.** In each map and budget, subtract FP16’s six log scores from knapsack’s scores and center the differences within question. Average the centered differences over training questions to estimate a class vector. Add it to held-out FP16 scores. The residual is knapsack constrained-decoding accuracy minus adjusted FP16 accuracy, pooled across held-out folds. Report raw generated accuracies, constrained accuracies, raw gaps, fitted offsets, and the residual in percentage points. [INFER]
2. **Question-dependent shift fraction.** For class pair \(i,j\), let \(d_{qij}\) be the knapsack-minus-FP16 change in the log odds of label \(i\) versus \(j\). The held-out residual is \(r_{qij}=d_{qij}-(b_i-b_j)\), using the training fold’s vector \(b\). Freeze the primary normalization as \(\kappa_q=\mathrm{mean}_{ij}\mathrm{mean}_q(r_{qij}^2)/\mathrm{mean}_{ij}\mathrm{mean}_q(d_{qij}^2)\), using all questions and weighting each of the 15 class pairs equally. Also report its square root. Use identical-input, same-device repeats on a fixed hash-selected subset spanning all represented classes to measure pairwise score noise. If total shift is indistinguishable from repeat differences, mark the ratio uninformative. Report scale-sensitive classifications explicitly. [INFER]
3. **Ordering.** Within each class pair, use questions with either gold class and rank them by the corresponding log odds. Report the knapsack-minus-FP16 AUROC difference per pair and its equal-pair mean. Ties receive half credit. Also report counts of positive–negative question pairs moving in either direction between correct order, tie, and reversed order. Compare changes with identical-input repeat scores. Missing classes make the affected estimate uninformative. Supply scores and paired bootstrap draws to the sibling ordering thread. [INFER]
4. **Generated-answer attribution.** Require at least 95% agreement between greedy output and constrained argmax for each arm and map used in an attribution. Use a fixed class-index tie break for constrained decoding. Tabulate discordant generated tokens, predicted classes, and correctness by question. Report the paired difference between the generated and constrained accuracy gains. If discordance changes the conclusion about the gain, restrict the finding to scores. [OBS:knowledge/claims.jsonl] [INFER]
5. **Uncertainty.** Use paired 90% intervals from 10,000 question-cluster bootstrap draws, shared across arms and maps. Keep every occurrence of a question in its original fold and refit the offsets with sampled multiplicities in each draw. Report all eight map–budget cells, class counts, and non-estimable intervals. [INFER]

## Decision rule

| Outcome | Interpretation and claim action after audit | Next stage |
|---|---|---|
| The generated gain is present, decoding checks pass, and all three C-0024 margins pass in every required cell. | Support constant-offset sufficiency on the archived population if the normalization is resolved or both scales agree. Report any small positive ordering effect separately. [INFER] | S8 interpretation. |
| An interval resolves beyond an offset margin. | Refute universal archived offset sufficiency and identify the failing cell. A residual accuracy breach alone does not identify a competing mechanism. [INFER] | S8 interpretation. |
| Ordering is equivalent, ranks are preserved above noise, and the lower bound for question dependence exceeds 0.10. | Support C-0026 for the qualifying population and report residual accuracy separately. [INFER] | S8 interpretation. |
| Ordering improves beyond +0.02 at 5.762 GiB with directional replication. | Report evidence for C-0025 to the sibling discrimination thread. If the interval is wholly between zero and +0.02, report both positivity and equivalence and leave the competing ledger rules unresolved. [OBS:knowledge/claims.jsonl] [INFER] | S8 interpretation with shared results. |
| Scores, noise checks, sample precision, decoder agreement, or the generated gain are insufficient. | Identify the unresolved cell and measurement. Preserve valid score-only results and leave unsupported attribution claims hypothesized. [INFER] | S8 records the limitation after audit. Return to S1 if a new diagnostic is needed. |

## Budget

- **Estimated GPU-hours:** 0 with complete compatible archived scores and repeats. Allow approximately 3 L40S GPU-hours for missing scores and repeats, subject to smoke-test timing. [INFER]
- **Maximum GPU-hours:** 3 for this registration. If the one-item extrapolation exceeds that allowance, report the missing coverage and revised estimate before any larger run. The charter ceiling is 64 GPU-hours per experiment. [OBS:CHARTER.md] [INFER]
- **Maximum active wall-clock:** One working day, excluding scheduler wait. Execution follows the S1 preregistration lock in S7. [OBS:process/PROCESS.md] [INFER]

## Pseudocode

```text
validate synthetic fixtures
join archived records by question, prompt, map, arm, and budget
verify terminated-score coverage, generated outputs, and hardware
recover missing compatible scores within the timed allowance
reproduce archived generated accuracies and measure repeat noise
for each budget and map:
    compute paired centered class-score shifts
    fit offsets on training questions and predict held-out questions
    measure residual accuracy, residual score fraction, and ordering
    tabulate rank transitions and generated-versus-constrained gain
resample underlying questions jointly and refit within fixed folds
report cell-level intervals, failed gates, and overlapping decisions
```
