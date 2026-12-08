At 5.155 GiB, the archived Qwen3-8B knapsack configuration beat `s0le`, the configuration selected for fidelity on prose, by **0.87 macro-score points**. The archived 95% confidence interval was **[+0.11, +1.60] points**, from one stored comparison at that budget. [OBS:CHARTER.md] Both proposals identify a direct test of C-0031 (the hypothesis that repeated questions made this interval too narrow): reproduce the archived score and interval, then draw all occurrences of each underlying question together. No corrected endpoint has been measured, so the claim remains hypothesized. [OBS:knowledge/claims.jsonl] [INFER]

## Convergent

- **Keep the comparison paired and preserve the score.** Both proposals use the two intact configurations, all original evaluation rows, and the original weights for the eight task families. The experiment changes which observations are drawn together when estimating uncertainty. Removing duplicate rows would change how much each question contributes to the score. [INFER]
- **Test both target budgets.** At 5.762 GiB the archived advantage was +1.06 points, with a 95% interval of [+0.38, +1.75] points, from one stored comparison. The primary prediction concerns 5.155 GiB. The registered falsifier requires positive query-clustered lower endpoints at **both** budgets. [OBS:CHARTER.md] [OBS:knowledge/claims.jsonl]
- **The archive motivates the test but leaves the answer open.** The historical analysis used a paired item bootstrap. In the TREC question-classification benchmark, 200 rows per task reduce to 175 distinct prompt hashes for coarse labels and 152 for fine labels. Some underlying questions also occur in both tasks. The effect on the macro interval depends on which configuration those repeated evaluations favor. [OBS:context/PROJECT_recent.md] [OBS:context/LEDGER.md] [OBS:process/directives.md] [INFER]
- **Historical and prospective precision are separate questions.** E-0001 (the fresh-question inventory and prospective power audit) ended inconclusively because the enlarged HELMET evaluation lacked a grid-search baseline. Replaying two archived configurations cannot settle C-0014 (precision of a fresh verdict against both baselines) or C-0023 (the effect detectable with 80% power in that verdict). [OBS:process/directives.md] [OBS:knowledge/claims.jsonl]

## Divergent

**A.** Compare four resampling units: individual rows, identical prompts within a task, underlying questions shared across tasks, and source documents where provenance permits. Report dependence in the paired differences at task and family level. The December 1 reader `icctl_read2.py` provides an implementation reference for duplicate-score checks and joint draws of shared hashes. Its earlier classification-control results do not establish the intact eight-family interval. A also proposes omitting each family in turn and, separately, repeating both configurations on the same accelerator. [OBS:context/PROJECT_recent.md] [OBS:candidates/A.md] [INFER]

**B.** Use two distinct identifiers. The exact evaluation instance, including its prompt variant, pairs the configurations. The underlying question, identified before inspecting scores, determines which pairs travel together in a bootstrap draw. A question that is difficult for both configurations may contribute little to uncertainty in their difference. B adds a draw-for-draw duplication check and distinguishes missing optional logits from a mismatched scored pair. The general sampling rationale is described in [*Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*](https://arxiv.org/abs/2411.00640). [FACT:arXiv:2411.00640] [OBS:candidates/B.md]

## Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A uses a macro variance multiplier near 1.36 as a crossing threshold. B uses the actual lower endpoint. Scaling the archived interval symmetrically gives a useful reference of roughly 1.17 times the width, or 1.36 times the variance. A percentile endpoint can move asymmetrically. [INFER] | Report the empirical endpoint, width ratio, and variance ratio from the same bootstrap draws. This costs no additional GPU time. [INFER] |
| A interprets a crossing under document clustering alone as evidence against the query claim. B requires the query result at both targets. Questions can span documents and documents can contain several questions, so the two partitions can cross. [INFER] | Tabulate query–document membership before opening scores. Compute both sensitivities where identifiers permit, then apply the registered decision to the two query endpoints. This fits within the CPU replay. [INFER] |
| A specifies four enlarged-verdict budgets. B requests all ten historical budgets. The archive records enlarged HELMET-200 results at 4.548, 5.155, 5.357, and 5.762 GiB. The other six have the smaller HELMET-50 evaluation. [OBS:context/LEDGER.md] | Inventory task and arm coverage at all ten budgets before scoring. Report available per-task results with their evaluation size and mark missing enlarged cells explicitly. Restrict enlarged macro comparisons to the four matched budgets. This costs one CPU metadata pass. [INFER] |

## Dropped

- **The proposed upper bound from counting duplicates.** Under identical within-question differences and equal variance across independent questions, 150 singletons and 25 pairs yield a coarse-task variance multiplier of \((150+25\times4)/200=1.25\). The analogous minimum-spread fine-task arrangement yields 1.48. These examples refute the claimed upper bound of 1.14. Neither value estimates the actual eight-family variance. [INFER]
- **A mandatory widening order and a causal interpretation of family omission.** Even nested partitions need not give successively wider paired intervals. Omitting a family changes the score being estimated. A sign change can identify sensitivity to that family but cannot identify the source of dependence. [INFER]
- **Same-device noise thresholds and universal rerun requirements.** The reported gold-answer log-probabilities of −6.06 and −6.10 came from different hardware conditions. They do not establish variation between repeated A100 runs or justify a 2% output-change threshold or a 0.4-point change in the paired gap. One additional run can reveal a discrepancy but cannot rule out run noise. [OBS:CHARTER.md] [INFER]
- **Automatic adoption of one sampling unit for all future verdicts.** The historical replay concerns a fixed pair of configurations and a particular question sample. Any change to the prospective verdict or power calculation requires its own sampling design. The earlier hybrid classification ablation remains closed. Neither review identified a fabricated citation. [OBS:knowledge/graveyard.jsonl] [OBS:reviews/R1.md] [OBS:reviews/R2.md] [INFER]

## Ranked shortlist

1. **Replay the archived interval with joint query draws.** This is the only proposal that measures the registered endpoints while preserving the original comparison. Estimated cost is a few CPU-hours and zero GPU-hours. [INFER]
2. **Omit one family at a time at 5.155 GiB.** Reuse the same replicates to show how much the gap and variance depend on each family. TREC accounted for about 59% of the recorded HELMET deficit, which motivates inspecting classification without assuming it drives the full macro interval. Marginal cost is small and requires zero GPU-hours. [OBS:context/LEDGER.md] [INFER]
3. **Optionally repeat both intact configurations at 5.155 GiB on A100.** Compare per-item tokens, discordant scores, and the paired macro gap against storage, with a single-item smoke test and a repeated half-precision control. This measures repeatability on fixed questions. A estimates roughly eight GPU-hours for the two-arm repeat, an unverified estimate. This is separate from the preregistered replay. [OBS:candidates/A.md] [INFER]

## Knowledge updates

C-0031 retains its hypothesized status. No new claim, experiment result, or graveyard entry follows from the design review. [OBS:knowledge/claims.jsonl] [INFER]

```refs-jsonl
{"id":"arXiv:2411.00640","title":"Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations"}
```

```matrix-csv
arXiv:2411.00640,"Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations","Uncertainty in language-model evaluations","Evaluation questions are sampled from a population","Paired score differences quantify uncertainty in comparisons","Statistical analysis","Application requires a sampling model appropriate to the questions","Supports the paired analysis; supplies no endpoint for the archived configurations"
```

~~~prereg
# Preregistration — Jointly resampling repeated evaluation questions

**In plain words.** The archived knapsack advantage at 5.155 GiB was only 0.11 macro-score points above zero at the lower end of its 95% interval. We will reproduce that interval and measure whether it includes zero when repeated occurrences of a question travel together in every draw. A second budget distinguishes failure of the lower-budget prediction from fulfillment of the registered falsifier. [OBS:CHARTER.md] [OBS:knowledge/claims.jsonl]

- Type: Discriminative diagnostic.
- Target claim: C-0031 (repeated questions make the archived knapsack advantage appear more precise at 5.155 GiB).
- Question: With the paired observations and score weights fixed, does query clustering widen the 5.155 GiB interval enough to include zero? [INFER]

## Hypotheses under test & predictions

| Explanation | Predicted observation | Observation against it |
|---|---|---|
| Repeated evaluations of a question systematically favor the same configuration. | The query-clustered interval widens and includes zero at 5.155 GiB. | Positive query-clustered lower endpoints at both targets satisfy the registered falsifier. |
| Source-document sharing affects the verdict beyond repeated questions. | The 5.155 GiB lower bound stays positive under query clustering but reaches or passes zero under document clustering. | A positive document-clustered lower bound fails this specific endpoint prediction. |
| Dependence has little effect on the historical conclusion. | Both query-clustered target lower bounds remain positive. | A resolved query-clustered crossing at either target defeats this joint prediction. |

These are predictions about resampling stored paired differences. Document and query effects can coexist. [INFER]

## Design

- **Manipulated variable.** Reproduce the archived paired row bootstrap. Then run within-task prompt, joint query, and provenance-based document bootstraps separately. The primary comparison uses the archive’s interval construction with joint query draws. [INFER]
- **Controls and baseline.** Freeze the archived scorer, interval algorithm, task and family weights, prompt variants, both intact configurations, and original rows. Recover the archived row strata from its scoring code and record them. Reproduce one stored paired macro estimate per budget at archive reporting precision. Reproduce the archived endpoints within quantified simulation and rounding error before interpreting a clustered endpoint. [INFER]
- **Model and data.** Use stored Qwen3-8B `m_helmet200_a100` and `m_lb16k_a100` outputs for knapsack and `s0le`, the associated scoring and provenance metadata, archived interval implementation, and December 1 `icctl_read2.py` as a reader reference. The full replay covers 4.548, 5.155, 5.357, and 5.762 GiB. Inventory all ten historical budgets for per-task reporting and identify the six smaller-evaluation budgets separately. No new inference runs are required. [OBS:context/LEDGER.md] [INFER]
- **Identity and draw counts.** Before inspecting differences, freeze an exact instance key for arm pairing and a provenance-backed underlying-question key for clustering. Verify task, prompt hash, variant, gold answer, scoring alignment, and output availability before classifying a pair as discordant. Within a common benchmark sampling frame, partition question IDs by task membership. For TREC these groups are coarse only, fine only, and shared. In each group containing \(n\) IDs, draw \(n\) IDs uniformly with replacement. Give every row for an ID its draw multiplicity in both arms and all corresponding budgets and tasks. Recompute row-weighted task scores in each draw, then apply the original macro weights. This conditions on the observed task-membership counts. Compare it with the archive’s strata and report any consequential conditioning difference using a matched row-control sensitivity. [INFER]
- **Documents and duplicates.** Freeze the source-document field and hash rule separately for each eligible task before examining scores. Report missing or ambiguous document mappings and restrict that sensitivity to comparable coverage. Check identical prompts for per-arm score agreement. Report mismatches and investigate provenance without averaging away differences or inferring hardware noise from them. Different variants of the same question can legitimately have different scores. [INFER]
- **Seeds and simulation error.** Use three independent bootstrap seeds, 17, 31, and 53, with 10,000 replicates each. These are resampling seeds for the same stored comparisons. Report seed-specific endpoints and pooled endpoints with 95% binomial order-statistic bounds for quantile simulation error. Allow archive rounding and account for archive simulation error where recoverable. If reproduction or an endpoint sign cannot be resolved, report the affected conclusion as inconclusive. [INFER]
- **Known-answer checks.** With one ID per row and identical strata and draws, row and query replicates must agree exactly. Doubling every synthetic row under its existing ID must leave each clustered replicate unchanged. In a large synthetic task with independent equal-weight queries, doubling the rows should shrink that task’s independently drawn row interval by about \(1/\sqrt{2}\). [INFER]
- **Cross-task covariance check.** Give coarse-only and fine-only queries paired differences of zero. Give two shared queries differences of 0 and 1 in both tasks. With one exclusive query per task and two draws from the shared group, the count \(K\) of shared successes takes values 0, 1, 2 with probabilities ¼, ½, ¼. Both task means must equal \(K/3\) in every draw, and their covariance must equal \(1/18\) under exact enumeration. Independent draws across the two tasks would lose that covariance. Run all sanity checks before interpreting real endpoints. [INFER]

## Metrics

The primary metric is the lower endpoint of the joint-query 95% interval for knapsack minus `s0le` at each target, in macro-score points. Record both endpoints, interval width, and the unchanged observed estimate. [INFER]

Report per-task and per-family paired counts, unique IDs, cluster sizes, within-query agreement on the winning arm, row and cluster variances, width ratios, and variance ratios. Report each task’s contribution to macro variance using its weighted covariance with the macro, including cross-task covariance. Inspect generated tokens and output types for discordant pairs. Audit gold-answer log-probabilities where available. Missing logits alone permit a verified scored pair to stand. Report the eight leave-one-family-out results at 5.155 GiB as sensitivity analyses. [INFER]

## Decision rule (outcome → next action)

| Outcome after validation and audit | Interpretation and ledger action | Next stage |
|---|---|---|
| The original lower bound is positive, the point estimate is preserved, and the wider joint-query interval includes zero at 5.155 GiB. | Support C-0031 for the historical comparison. Report the 5.155 GiB advantage as unresolved under query sampling and notify the main thread. | S8 synthesis after S7 audit. |
| Joint-query lower bounds are positive at both 5.155 and 5.762 GiB. | Refute C-0031 under its registered falsifier. Record any document-only crossing as a separate sensitivity. | S8 synthesis after S7 audit. |
| Only 5.762 GiB crosses zero, or another validated pattern meets neither rule. | Record the actual endpoints and which prediction failed. Retain hypothesized status. | Return to S1 diagnosis after audit. |
| Pairing, identities, replay, conditioning, or sanity checks fail, a required task has only one eligible query cluster, or simulation error could change the applicable decision. | Report the affected estimate as inconclusive, identify the missing evidence, and retain hypothesized status. If the archive already made joint query draws, record that finding before interpreting any difference. | Return to S1 for repair or reassessment. |

Lock the preregistration before entering S7 for execution and audit. Changes to the prospective grid comparison or power claim require independent evidence. [INFER]

## Budget

- Maximum GPU-hours: 0.
- Estimated work: a few CPU-hours. Planning cap: eight hours of job wall-clock time, excluding queue time. The cap and resampling seeds are design choices. [INFER]

## Pseudocode

```
inventory archived coverage and recover scoring and row-bootstrap rules
freeze instance, query, membership, and eligible document keys without arm differences
run singleton, duplication, and exact shared-query covariance checks
validate paired outputs and investigate duplicate inconsistencies
reproduce archived estimates and intervals
for each seed and resampling unit:
    draw cluster counts within the frozen strata
    carry counts to all matched rows, arms, tasks, and budgets
    recompute weighted task scores and the original eight-family macro
report endpoint simulation bounds, covariance contributions, and sensitivities
apply the query decision rule only after validation and audit
```

## Operations and security

Use the CPU-only `python -m rloop job` route with the engine-assigned experiment ID, zero GPUs, `cpu-max10`, `nogpu`, 32 GB, and the designated `cpu_job.sh` wrapper. Place new analysis code under `SJ/actquant/search/tests/rloop/`. Read only the named archive and analysis inputs. Use no GPU jobs or Slurm time flag. [OBS:process/directives.md]

Never inspect credentials, print `HF_TOKEN`, read private authentication directories, or read batch scripts without filtering `HF_TOKEN`. Avoid system-wide searches, `sacct`, batch-script extraction, and broad process matching or killing. Cancel only jobs created for this experiment, use exact process IDs, and follow the project’s node-specific ghost-container cleanup procedure after cancelling a running container job. Use new script files, clean up job-owned temporary files, and leave git commits to explicit PI request. Record audited results through the project knowledge engine and append the dated pointer at the unique designated anchor in the project log. [OBS:experiment_template/prereg.md]
~~~

~~~brief
**What changed.** We now have a test for whether repeated questions account for the apparent precision of the lower-budget verdict. The verdict itself has not changed.

**Question.** Would the knapsack configuration’s advantage over the configuration selected for prose fidelity still exclude zero if all occurrences of each question were sampled together?

**Result.** At 5.155 GiB, one archived comparison gave knapsack a 0.87-point advantage on the eight-family average, with a 95% confidence interval of +0.11 to +1.60 points. We will keep every score and weight, reproduce that interval, and change which rows are drawn together. A synthetic calculation checks that a question shared by two classification tasks receives the same draw count in both.

**Why we think so.** The archive documents duplicate prompts and shared questions. Whether they consistently favor the same configuration is unknown. The expected effect on the interval is reasoning only.

**What would prove it wrong.** C-0031 (repeated questions erase the lower-budget result) is falsified if the query-clustered lower bounds stay positive at both 5.155 and 5.762 GiB.

**Disagreements.** One model emphasized variance inflation and shared documents. Both are informative diagnostics, but the registered decision uses the measured query-level endpoints.

**Next.** Lock the design, replay the stored scores, and audit the result. Estimated cost is a few CPU-hours and zero GPU-hours.
~~~