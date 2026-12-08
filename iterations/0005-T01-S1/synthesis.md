On 175 archived TREC coarse question-classification prompts, the unchanged knapsack comparator scored 78.9% accuracy under the original label names, versus 68.0% for the 16-bit floating-point reference (FP16) at both 5.155 and 5.762 GiB. These are results for one fixed configuration per arm, without independent model-seed replication. [OBS:context/PROJECT_recent.md] The best first experiment is to estimate six class-preference offsets on some questions and test whether they reproduce the knapsack’s scores and accuracy on held-out questions. The design can distinguish several mechanisms, but the archive’s score coverage and the precision attainable on 175 questions are still unknown. [INFER]

## Convergent

Both candidates target C-0024 (a constant class preference explains the knapsack gain under each fixed label map). Its competitors are C-0025 (the knapsack improves the ordering of questions belonging to different classes) and C-0026 (the score shift depends on the question while preserving that ordering). The nearest prior measurement, the archived R17 label-renaming probe, found that most errors under renaming followed the underlying class. That observation motivates all three explanations and distinguishes none of them. [OBS:knowledge/claims.jsonl] [OBS:context/LEDGER.md]

Both candidates would reuse the same intact models and the same questions under the original label map and three renamings. Adding a constant to all questions’ log odds for a given class pair preserves their ordering exactly, yet can change the predicted class on questions near a decision boundary. Three measurements are therefore needed in each map and budget: the change in ordering, the accuracy gap left after applying the estimated offsets, and the fraction of the score shift that still varies by question. Matching accuracy alone is compatible with all three mechanisms. [INFER]

## Divergent

- **A — transfer to fresh questions.** Freeze the archive-derived offsets and apply them to 500 deduplicated TREC training-split questions. Measuring the raw gain again tests whether it generalizes beyond the questions that motivated the hypotheses. Applying the frozen offsets tests the stronger prediction that the *same* preferences transfer. [INFER]
- **A — comparison arm and accuracy ceiling.** Include `s0le`, the existing prose-fidelity search pick. Its 68.0% original-map accuracy at 5.762 GiB matches FP16, making it informative to inspect whether equal accuracy conceals class-specific shifts. Separately, the maximum archived accuracy achievable by adding a constant class vector to FP16 is a descriptive ceiling on what such a correction could buy. An oracle using gold labels cannot establish which shift the knapsack actually produced. [OBS:context/PROJECT_recent.md] [INFER]
- **A — content-free query probe.** After detecting an offset, replace the question with an empty or neutral input while retaining the demonstrations. Alignment between the resulting preference shift and the real-question offset would show that the preference can persist without question content. It would leave its cause open. [INFER]
- **B — link scores to generated answers.** Estimate offsets from the magnitudes of paired complete-label log scores. Keep every renaming of a question in the same fold, refit inside each bootstrap draw, and require at least 95% item-level agreement between greedy generation and highest-scoring terminated label in every arm and map used for attribution. Report how discordant items change the *between-arm gain* even when the gate passes. [OBS:knowledge/claims.jsonl] [INFER]
- **B — distinguish stable accuracy from stable scores.** Doubling all scores preserves the winning label and every pairwise ordering while changing score margins by a question-dependent amount. This known-answer fixture tests whether the analysis detects a failure that both accuracy and ordering can miss. Report individual class pairs, repeat-score noise, and any overlap between practical equivalence and a positive ordering effect. [INFER]

## Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A fits the knapsack’s winning labels. B fits the paired score shifts. Only the latter directly estimates the quantity named in C-0024. [INFER] | Run both fits on CPU on a planted constant shift with one winning label throughout training and a different held-out winner. The hard-label objective can reward arbitrarily increasing the training winner’s bias. Use score recovery for the primary test and keep decision fitting descriptive. **0 GPU-hours.** [INFER] |
| A expresses question dependence on a root-mean-square scale. B uses squared residual magnitude divided by squared total magnitude. The ledger gives a threshold of 0.10 without specifying the scale. [OBS:knowledge/claims.jsonl] | Before opening model contrasts, check the original registration for a definition and run a CPU fixture with 20% residual root-mean-square magnitude. It yields 0.20 on one scale and 0.04 on the other. The preregistration below explicitly adopts B’s squared scale and reports both. If the original definition cannot be established and the verdict depends on the choice, retain that ambiguity in the ledger. **0 GPU-hours.** [INFER] |
| A would start fresh replication concurrently. B prioritizes an archive-only conclusion. [OBS:candidates/A.md] [OBS:candidates/B.md] | Check archive completeness and forecast paired interval widths from the archive’s question-level discordances for a sample of 500. This costs **0 GPU-hours**. The actual transfer question requires fresh scoring, estimated at **12 GPU-hours**. [INFER] |
| A routes a decisive result toward new hypothesis formation. B calls the immediate next step experiment preregistration in S7. [OBS:candidates/A.md] [OBS:candidates/B.md] | The stage map resolves the procedural question at **0 GPU-hours**. S1 supplies the preregistration, S7 executes and audits it, and S8 interprets an audited result. Later hypothesis formation depends on that result. [OBS:process/PROCESS.md] |

## Dropped

- Drop the hard-winner fit as grounds for rejecting a constant score offset, and drop aggregate accuracy reproduction as a substitute for item-level decoder agreement. The first can fail to recover a planted offset. The second can conceal two decoders getting different questions right. Retain aggregate reproduction as a data-integrity check. [INFER]
- Drop the assumption that `s0le` is a known zero-offset control. Equal accuracy permits cancelling class-specific gains and losses, and the cited equality applies only at 5.762 GiB under the original map. The planted constant-shift fixture supplies a known answer. [OBS:context/PROJECT_recent.md] [INFER]
- Drop automatic closure of the sibling ordering thread, the prediction that better ordering must change accuracy by over two percentage points, and the inference that equal pairwise area proves identical ranks. Opposite rank reversals can cancel even within a single class pair. [INFER]
- Drop claims of guaranteed precision from 500 fresh questions, use of cross-hardware differences as a pure noise estimate, and retirement of an archive-specific explanation after failed fresh transfer. These address different sources of uncertainty. [INFER]
- Omit the unverified literature citation and the ancillary deficit-attribution percentage. The former was an unverified recollection in the candidate text. The latter was attributed to the wrong project-log entry and is unnecessary for the diagnostic. Neither review identified fabrication. [OBS:reviews/R1.md] [OBS:reviews/R2.md]

## Ranked shortlist

1. **Held-out offset test on the archive.** It measures all three competing predictions on the population where the gain was observed, for **0 GPU-hours** with complete compatible scores and repeat records, or approximately **3 L40S GPU-hours** for a missing-score pass. This is the strongest discrimination per GPU-hour. [INFER]
2. **Fresh-question replication and frozen-offset transfer.** Use 500 questions deduplicated against verdict and diagnostic manifests, the original map and one renaming, the same 16K demonstration template, FP16, both knapsacks, and the higher-budget `s0le` arm. Record generated accuracy, ordering, residual accuracy, and question-dependent score shifts. A replicated gain with successful frozen-offset transfer strengthens generalization. A replicated gain with failed transfer limits the offset’s reach. A precisely absent gain limits the original observation to its population. Wide intervals leave transfer open. Check same-device repeat argmax agreement against 99%, report any A100–L40S comparison separately, and inspect baseline accuracy shifts for population differences. Estimate **12 GPU-hours** after a one-item smoke test. [INFER]
3. **Content-free preference probe, conditional on a measurable offset.** Score five neutral inputs per map under four maps with FP16 and both knapsacks. Compare the direction of the six-class shift with the archive estimate and measure how much real-question accuracy changes after subtracting each arm’s content-free preference. Check whether FP16’s favored labels correspond to its overpredicted labels on real questions. Alignment and gap reduction would motivate a mechanism study. Failed alignment leaves a real-question-specific offset possible. Estimate **1.5 L40S GPU-hours** after a one-item smoke test. [INFER]

## Knowledge updates

No experiment was executed in this synthesis. C-0024, C-0025, and C-0026 remain hypothesized. No new claim, reference, or graveyard entry is warranted. [OBS:knowledge/claims.jsonl] [INFER]

~~~prereg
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
~~~

~~~brief
**What changed.** We now have a test for whether a fixed preference among six answer labels explains the knapsack comparator’s TREC coarse accuracy gain. The mechanism is still unknown.

**Question.** Does compression favor some labels by a constant amount, or does it change which questions the model distinguishes correctly?

**Result.** On the original label map, the knapsack scored 78.9% versus 68.0% for the 16-bit floating-point reference at both 5.155 and 5.762 GiB, with one fixed configuration per arm. We propose learning the preference shifts on half the archived questions and applying them to the other half, then swapping halves. We will also check whether the label scores reproduce the generated answers on the questions responsible for the gain.

**Why we think so.** The accuracies come from the project log. The diagnostic rests on mathematical reasoning: adding a constant to a class pair’s log odds preserves the ordering of questions for that pair. No audited experiment has established the explanation.

**What would prove it wrong.** A held-out accuracy gap clearly outside ±2 percentage points, a material ordering change, or score shifts that vary too much by question would contradict the explanation.

**Disagreements.** The models differed on how to fit offsets, how to normalize question dependence, and when to test fresh questions. The proposed test fits paired scores and reports both normalization scales.

**Next.** Inspect the archived score records at zero GPU cost. Missing scores may require about three L40S GPU-hours. A separate 500-question transfer test would cost about 12 GPU-hours.
~~~