E-0023 (paired scoring of the hard-cap grid and intact knapsack) passed audit. I recomputed the task scores and bootstrap intervals from the four raw decoding files. Both intervals include zero, so the preregistered rule carries both comparator orderings into prospective planning at both memory caps. [OBS:results_inbox/E-0023/results/runs/] [OBS:results_inbox/E-0023/prereg.md] [OBS:results_inbox/E-0023/audit.json]

## Analysis

### Preregistered decision

C-0073 (historical grid comparators exceeded the repository memory caps) remains supported by the earlier memory replay. E-0023 asked which of the eligible replacements and the intact knapsack should set the planning margin. At each cap, a strictly positive lower bound would favor grid, a strictly negative upper bound would favor knapsack, and an interval containing zero would retain both orderings. An integrity or resource failure would send the affected comparison to redesign. The engine recorded `none` because the preregistration contained no win or kill rows. The manual decision is unresolved ordering at both caps, consistent with that engine result. [OBS:knowledge/claims.jsonl] [OBS:results_inbox/E-0023/prereg.md] [OBS:results_inbox/E-0023/verdict.json]

### Scores and uncertainty

Four configurations were decoded once each with seed 0, greedy decoding, Qwen3-8B at 16,384 tokens, and A100-80GB hardware. Each budget comparison used the same 100 paired question clusters per task across six tasks. The table reports grid minus knapsack in percentage points (pp). Spread is the standard deviation across 10,000 task-stratified paired bootstrap draws at seed 0, with each draw shared across budgets. The two 97.5% marginal intervals target 95% joint coverage by Bonferroni. [OBS:results_inbox/E-0023/results/runs/] [OBS:results_inbox/E-0023/results/analysis/summary.json] [INFER]

| Repository cap | Equal-weight task mean ± bootstrap spread | 97.5% marginal interval | Preregistered action |
|---|---:|---:|---|
| 5.155 GiB | −0.33 ± 1.05 pp | [−2.67, +2.00] pp | Carry both orderings |
| 5.762 GiB | +0.50 ± 0.77 pp | [−1.17, +2.33] pp | Carry both orderings |

The following scores and counts were recomputed from the raw rows. Each score cell gives native score percentages for grid and knapsack, followed by the paired difference in percentage points. Each token count is the number of question pairs whose generated token sequences differ, out of 100 pairs. [OBS:results_inbox/E-0023/results/runs/]

| Task | 5.155 GiB score, grid / knapsack (difference) | Token sequences differ | 5.762 GiB score, grid / knapsack (difference) | Token sequences differ |
|---|---:|---:|---:|---:|
| JSON key-value lookup | 100 / 99 (+1) | 82 | 100 / 100 (0) | 77 |
| KILT Natural Questions | 39 / 39 (0) | 75 | 46 / 46 (0) | 50 |
| KILT TriviaQA | 80 / 82 (−2) | 69 | 87 / 84 (+3) | 37 |
| KILT HotpotQA | 43 / 42 (+1) | 65 | 46 / 47 (−1) | 40 |
| Banking77 in-context classification | 82 / 84 (−2) | 9 | 85 / 83 (+2) | 4 |
| CLINC150 in-context classification | 89 / 89 (0) | 9 | 95 / 96 (−1) | 2 |

The root-mean-square within-task paired standard deviations were 0.259 and 0.187 on the unit score scale at 5.155 and 5.762 GiB, respectively. Cross-budget bootstrap covariance was −0.0078 pp², with correlation −0.010. These are inputs for comparator-ordering sensitivity calculations. A future trial also needs paired variability for the locked candidate against each baseline. The other eight budgets and the historical eight-family verdict were unscored. [OBS:results_inbox/E-0023/results/analysis/summary.json] [INFER]

### Output and integrity checks

- All 2,400 outputs parsed. All 400 JSON key-value outputs reached the 100-token generation ceiling. For Natural Questions, TriviaQA and HotpotQA, ceiling-hit counts were respectively 13/6, 3/3 and 10/4 at 5.155 GiB, and 7/6, 3/2 and 3/6 at 5.762 GiB, in grid/knapsack order out of 100 questions per arm. Neither classification task hit its ceiling. On the sole JSON score disagreement, both arms began with the same generated token and had it ranked first in the saved logits. The knapsack returned `…9a63…` where the expected value and grid output contained `…9a60…`. That row locates the disagreement later in generation, where the saved first-step logits cannot identify its cause. [OBS:results_inbox/E-0023/results/runs/] [OBS:results_inbox/E-0023/results/analysis/task_table.csv] [INFER]
- The four files contain the same 600 unique task-cluster keys with matching prompt hashes. Repository memory slack was 1,812,766 bytes for grid and 12,766 bytes for knapsack at 5.155 GiB, and 11,171,141 and 14,597 bytes at 5.762 GiB. The real one-question smoke test passed. All three synthetic checks passed after retry. Identical arms produced zero in every draw, one corrected score among 100 in one task changed the six-task mean by exactly one-sixth of a percentage point, and a changed prompt hash rejected the pair. The increment test calculated the macro inline, so the independent raw-row recomputation provides the separate check on the production mean. [OBS:results_inbox/E-0023/results/prep/manifest.json] [OBS:results_inbox/E-0023/results/smoke/smoke_check.json] [OBS:results_inbox/E-0023/results/analysis/known_answer.json] [OBS:results_inbox/E-0023/code/analyze.py]
- All nine first tokens that differed from the first stored top-20 token tied at the maximum saved logit. The raw split is **five at 5.155 GiB and four at 5.762 GiB**, reversing the executor’s split. Seven were on Natural Questions, with one each on HotpotQA and TriviaQA. These rows remain valid. The report’s primary scores and intervals match the raw recomputation. [OBS:results_inbox/E-0023/results/runs/] [OBS:results_inbox/E-0023/results/analysis/first_token_ties.json] [OBS:results_inbox/E-0023/exec_report.md]

### Deviations and alternative explanations

The automatic smoke launch attempted to execute prose and exited with code 127. The intended one-question probe passed before full decoding. A pending smoke submission was reported cancelled and resubmitted. The first synthetic test failed during Boolean serialization and passed after correction. All four arms were rescored. Each knapsack arm reproduced the prompt hashes, text and scores for all 60 of its pilot questions. The two adopted 5.762 GiB jobs lacked structured job-time fingerprints, although the audit verified the commands and hardware from scheduler logs and matched the raw rows to the registered panel. The historical-output inventory was omitted, leaving historical replay feasibility unverified. These issues did not change eligibility or either diagnostic estimate. [OBS:results_inbox/E-0023/audit_codex.md] [OBS:results_inbox/E-0023/exec_report.md]

Compute accounting remains unresolved. The executor lists about 4.99 GPU-hours, and the audit finds about 5.39 GPU-hours if the adopted smoke entry is included. Both figures are within the 8 GPU-hour ceiling. The engine’s recorded zero GPU-hours conflicts with the documented decoding runs. [OBS:results_inbox/E-0023/results/jobs.jsonl] [OBS:results_inbox/E-0023/audit_codex.md] [OBS:results_inbox/E-0023/audit.json]

Question-sampling variability is the strongest explanation for the unresolved ordering. At each cap, the bootstrap spread exceeds the absolute point estimate, and tasks favor different arms. A prompt mismatch or first-step logit defect has little support after the pairing and tie checks. Task-specific generation length and answer differences are visible, but a single decoding run per arm gives no estimate of run-to-run sensitivity, and first-step logits provide limited evidence about later answer divergence. Eligibility is also conditional on the repository memory convention. [OBS:results_inbox/E-0023/results/runs/] [OBS:results_inbox/E-0023/results/analysis/summary.json] [OBS:research/T12.md] [INFER]

## Open questions

- **How much would comparator order affect prospective power?** Use the paired variance and covariance in a CPU-only sensitivity calculation spanning both orderings at both caps. C-0023 (paired variability may limit power to beat both baselines) remains hypothesized because the baseline comparison lacks a locked prospective candidate and non-target coverage. [OBS:knowledge/claims.jsonl] [OBS:results_inbox/E-0023/results/analysis/summary.json] [INFER]
- **Could historical replay change a decision?** First inventory matches by configuration, prompt and scorer on the CPU. Consider a redesign only if eligible pairs exist and a precision calculation identifies a planning decision they could change. [OBS:results_inbox/E-0023/prereg.md] [OBS:results_inbox/E-0023/audit_codex.md] [INFER]

## Ranked shortlist

1. Carry both ordering scenarios and the measured paired variability into prospective power planning. This preserves the preregistered decision and requires no new decoding. [INFER]
2. Close the diagnostic thread after handoff. Reopen for historical replay only when matched artifacts and a decision-relevant precision target are available. This thread has no queued experiment to cancel. [OBS:PROMPT.md] [INFER]

## Knowledge updates

Keep C-0073 supported and C-0023 hypothesized. Record the panel result as a finite-panel observation. [OBS:knowledge/claims.jsonl] [OBS:results_inbox/E-0023/results/runs/] [INFER]

```claims-jsonl
{"op":"add","id":"C-0088","kind":"observation","title":"Hard-cap baselines have unresolved ordering","statement":"For Qwen3-8B at 16,384 tokens on the locked six-task diagnostic panel of 100 paired clusters per task, the hard-cap grid minus intact knapsack equal-weight score difference was −0.33 percentage points at 5.155 GiB and +0.50 percentage points at 5.762 GiB, with both paired 97.5% marginal intervals spanning zero.","status":"observed","evidence":[{"type":"experiment","ref":"E-0023"}],"parents":["C-0073"],"predictions":["Reanalysis of the 2,400 frozen output rows with a 10,000-draw paired cluster bootstrap at seed 0 will recover intervals of [−2.67, +2.00] and [−1.17, +2.33] percentage points at 5.155 and 5.762 GiB, respectively, to two decimal places."],"falsified_by":"A verified reconstruction from the frozen output rows and registered resampling procedure that changes either point estimate or either interval beyond rounding would contradict the reported finite-panel result.","source":"A"}
```

```threads
threads:
  - problem: C-0073
    key_hypothesis: null
    key_solution: null
    why: "The audited comparisons leave both baseline orderings plausible at both primary caps, so prospective power planning should carry both orderings and the final trial should retain both baselines."
```

~~~brief
**What changed.** The corrected grid now has paired benchmark scores against the intact knapsack at both primary memory caps, and the ordering remains unresolved at both.

**Question.** Which baseline should set the planning margin for the prospective search trial under the repository memory cap?

**Result.** E-0023 (paired benchmark scoring of the corrected grid and intact knapsack) found that the grid scored 0.33 percentage points lower at 5.155 gibibytes and 0.50 points higher at 5.762 gibibytes. The 97.5% intervals were −2.67 to +2.00 and −1.17 to +2.33 percentage points, respectively. Each comparison used one decoding run per configuration and 100 paired questions per task across six equally weighted tasks.

**Why we think so.** The experiment passed audit, and an independent calculation from the raw outputs reproduced both intervals. All nine apparent first-token discrepancies were ties at the maximum stored logit.

**What would prove it wrong.** A verified replay that changes either interval would overturn the reported panel result. A separate valid interval wholly on one side of zero would resolve the ordering for that comparison.

**Disagreements.** Independent reviewer verdict pending.

**Next.** Carry both orderings into prospective power calculations using the measured paired variability. We do not know yet whether the older outputs support a matched historical comparison. A CPU inventory is the cheapest check if that comparison could change a decision. The planning handoff requires zero GPU-hours.
~~~

~~~research-md
# Fair grid comparisons under a hard memory cap — research overview

## Problem

C-0073 (historical grid comparators exceeded their memory caps) affects attempts to improve long-context language-model compression. The project searches across weight precision, attention key and value cache precision, and cache pruning. Its prospective trial needs eligible versions of both grid and knapsack to judge an improvement at the same memory limit.

## What is established

E-0021 (audited replay of the historical grid picker) reproduced ten archived choices from a pool of 520 Qwen3-8B configurations at 16,384 tokens. All ten exceeded their repository caps. The historical choices at 5.155 and 5.762 gibibytes were 26,498,786 and 25,903,195 bytes over, respectively. The replay reproduced the choices, and the exact historical software revision remains uncertain.

C-0086 (grid eligibility depends on memory accounting) records that corrected grid row 344 fits the 5.155-gibibyte repository cap by 1,812,766 bytes but exceeds it when rotary-cache bytes or packed-word storage are counted. At 5.762 gibibytes, row 89 fits all four tested conventions, with at least 973,733 bytes to spare. E-0010 (audited recount of the intact knapsack and existing search pick) found that both fit the two primary repository caps and that the knapsack exceeds both under packed-word accounting.

C-0087 (the hard cap improved calibration divergence at two labels) records that the audited replay found lower stored calibration divergence at 4.548 and 6.165 gibibytes and higher divergence at the other eight exact historical labels.

E-0023 (audited paired benchmark comparison of corrected grid and intact knapsack) scored the two eligible configurations at each primary cap. C-0088 (unresolved comparator ordering on the diagnostic panel) records the result. With one greedy decoding run per configuration and 100 paired questions in each of six equally weighted tasks, grid minus knapsack was −0.33 percentage points at 5.155 gibibytes, with a 97.5% interval of −2.67 to +2.00 points. At 5.762 gibibytes it was +0.50 points, with an interval of −1.17 to +2.33 points. The spread across question resamples was 1.05 and 0.77 points, respectively. The audit verified the paired prompts and resolved all nine apparent first-token discrepancies as ties at the maximum saved logit. For example, the one key-value lookup loss at 5.155 gibibytes came from a later character substitution in the knapsack output despite both configurations generating the same first token.

## Current hypotheses

C-0023 (paired variability may make it hard to demonstrate a prospective win over both baselines) remains hypothesized. The diagnostic comparison estimates how the two rivals vary on the same questions. Testing the power hypothesis requires paired scores for a locked prospective pick against both rivals and coverage of non-target budgets.

## Tried and dropped

The audited replay answered the separate question of how the historical picker admitted over-cap configurations. It also ruled out a uniform calibration penalty from enforcing the cap because the stored calibration score improved at two labels.

## Open questions and next step

Carry both rival orderings at both primary caps into planning and use the measured variability as an input. Keep both baselines in the prospective trial and preserve the reserved questions for that trial. The other eight budgets and historical eight-family verdict were unscored in the paired diagnostic.

We do not know yet whether the older benchmark outputs can be matched by configuration, prompt and scorer. A CPU inventory is the cheapest check if replay could change a specific decision. Scope any future comparison under a different memory formula by checking eligibility for every intact arm before scoring.
~~~

The registered comparison supplied the planning inputs it could estimate. A further comparator-only run has no identified decision to settle, so the vote closes this diagnostic thread after the handoff. [INFER]

```vote
next: STOP
focus: [C-0073]
reason: "Close the diagnostic thread for C-0073 (historical grid comparators exceeded their memory caps) after handing off both baseline orderings and the measured paired variability for prospective power planning."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```