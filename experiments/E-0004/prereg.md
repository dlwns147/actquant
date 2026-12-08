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
