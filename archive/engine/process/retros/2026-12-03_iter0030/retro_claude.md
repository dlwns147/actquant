# Retro, iteration 30: engine 0.11–0.13, iterations 1–31

**Summary.** Over 30 iterations the loop spent $89 and 87 M input tokens but only 0.80 of its 1,500 GPU-hours (0.05 %). None of its 63 claims has been resolved: 38 are still "hypothesized" and none is "supported" or "refuted" [OBS:STATE.yaml] [OBS:knowledge/claims.jsonl]. Citation checking works well. The faithfulness gate does not: 6 of the last 7 syntheses were rejected twice and applied anyway [OBS:recent/*/decision.yaml]. Most of the waste comes from full think cycles that only decided to wait, and from preregistering follow-up children before the parent experiment had reported. I am confident in the counts below. Where I give causes, they are inference.

## 1. What worked
- **Citations.** All 24 checked references were verified (iterations 1, 2, 3, 17, 28, 30, 31), with zero fabrication flags [OBS:process/metrics.jsonl].
- **Queue and audits.** E-0003 (search-seed near-ties), E-0004 (repeated-query intervals) and E-0010 passed audit after 1–2 fix rounds (iterations 20, 21, 23) [OBS:process/metrics.jsonl].
- **A cheap falsification.** E-0012 tested whether answer agreement under prompt shuffles (C-0042) predicts the archived winner. The predicted sign was wrong at 3 of 4 budgets. That is a decisive negative result for almost no GPU time, even though the audit failed on missing logs and a truncated-axis figure [OBS:experiment/audit_codex.md].
- **Graveyard use.** Iteration 16 graveyarded a proposal (G-0146) instead of queuing it [OBS:recent/0016-T07-S1/apply_log.md].

## 2. Waste
- **Think cycles that only decided to wait.** In iterations 16, 18 and 28, both models voted "wait for the running E-xxxx; nothing else is worth designing". Each still ran independent answers, reviews, a synthesis and a check, about $3–5 per iteration judging by the cumulative-spend deltas [OBS:recent/0016,0018,0028/decision.yaml] [INFER].
- **Children queued before the parent was tested.** Iteration 28 added five child claims (C-0049…C-0053) and three tickets (E-0015/16/17), all depending on E-0012. E-0012 then contradicted the parent claim C-0042 [OBS:recent/0028-T11-S1/apply_log.md] [OBS:experiment/audit_codex.md]. Iteration 31 did the same for C-0039: it added seven children (C-0057…C-0063) while the deciding experiment E-0011 was still running [OBS:recent/0031-T10-S3/apply_log.md]. Synthesis check (item 5c, queue admission) should have caught both.
- **GPU budget unused.** The directive asks for many GPU-based tests of new metrics and methods (PoCs) in parallel. Almost every prereg so far is a zero-GPU archive analysis [OBS:STATE.yaml queue].

## 3. Failure patterns
- **The gate is a rubber stamp.** Syntheses were "rejected twice, applied anyway" in 12 iterations (2, 4, 6, 8, 10, 14, 16, 18, 27, 28, 30, 31). Because the fallback is to apply anyway, unapproved claims and preregs go straight into the ledger [OBS:STATE.yaml].
- **Self-preference.** In 36 of 38 blind reviews, the reviewer preferred its own candidate [OBS:process/metrics.jsonl]. Blinding did not work.
- **Uneven fatal-flaw counts.** Codex found fatal flaws in every one of Claude's 19 candidates (35 in total). Claude found fatal flaws in 7 of Codex's 19 (9 in total) [OBS:process/metrics.jsonl]. This could mean weaker Claude outputs or leniency from Claude. We don't know which; the cheapest check is to see how many of those flags each synthesis accepted.
- **Stale claim IDs after renumbering.** The engine renumbered claims after concurrent threads collided (iteration 18: C-0046→C-0047; iteration 30: C-0049→C-0054). Ledger text and preregs written with the old IDs can now point to another thread's claim [OBS:recent/0018,0030/apply_log.md].
- **GPU accounting.** E-0003 logged 0.80 GPU-h as "self_reported" with 0 jobs, so it bypassed measured accounting [OBS:process/metrics.jsonl].
- **Charter scope is not checked as a gate.** Iteration 8 (T04) re-quantized the knapsack's allocation, which the charter likely forbids. The synthesis was applied anyway, and only a later PI cancellation stopped it [OBS:STATE.yaml resolved_human].

## 4. Directive conflicts
- The 12-03 02:30 directive says each S2/S3 answer must give at least three competing, derived **metrics or methods**. Iteration 30 (S3) instead produced json_kv mechanism hypotheses (C-0054–C-0056). Iteration 31 produced mechanism children rather than the metric restatement that iteration 27 voted for [OBS:recent/0030,0031]. No check enforces the directive.
- The directive wants a GPU PoC for each idea thread "now". The S1 prompt forbids proposing methods, and a metric must pass through S3, S5 and S6 before any PoC can run. T10 is at S5 after 4 iterations and still has no metric PoC [OBS:rloop/prompts/S1_diagnose.md] [INFER].

## 5. Proposed changes

| # | Fixes | Change | Type | Risk | Success metric |
|---|---|---|---|---|---|
| P1 | Think cycles that only decide to wait (§2) | If a thread's previous round-1 votes both said "wait for running E-x" and E-x is still running, skip that thread's think cycle until E-x finishes. | gate/budget/rule | A thread sits idle while it could design something else | USD per iteration that changes no claims, down ≥50 % |
| P2 | Children of untested parents (§2) | Add to S1, S3 and synthesis_check 5c: "Do not add child claims or `Depends on` tickets for a claim whose deciding experiment has not reported. Write one 'if X then Y' line instead." Also: on S8 falsification, the engine auto-cancels dependent tickets. | prompt-wording + rule | Slower follow-up after a positive result | Fraction of queued tickets cancelled after the parent reports; growth rate of hypothesized claims |
| P3 | Directive non-compliance (§4) | Add synthesis_check item 8: "List each quantitative requirement in the newest directives and confirm the synthesis meets it; reject if not." | prompt-wording | More rejections | Share of S2/S3 syntheses with ≥3 metric/method candidates |
| P4 | Rubber-stamp gate (§3) | On a second rejection, apply only the brief and votes. Hold claims and preregs as "unreviewed" until a later synthesis or the PI approves them. | gate/budget/rule | Slower ledger growth | Approval rate; repeated-issue count |
| P5 | Stale IDs (§3) | When the engine renumbers a claim, rewrite references in the synthesis, prereg and claim text, or reserve ID blocks per thread. | gate/budget/rule (engine) | Low | Zero dangling references in an ID audit |
| P6 | Scope leaks (§3) | Add a fatal-flaw checklist line to review.md: "Does any proposal use knapsack configs or allocations, J variants, or verdict data?" | prompt-wording | Low | PI scope cancellations per 10 iterations |

## 6. Roadmap check
- **R1 (auto-applied retro patches): not met.** The changelog has 0 applied retro proposals; the trigger needs ≥3.
- **R2 (prompt replay): not met.** `prompt_versions` is 5 (≥2), but `late_kill_rate` is null in both periods and `fabrication_flags_per_review` is 0.0 in both, so nothing got worse.
- **R3 (pairwise tournament): not met.** `round2_rate` is 0.2, below 0.3, and there have been no S5 kills of top-ranked candidates.
- **R4 (metric charts): not met.** `metrics_lines` is 349 (below 2000) and `iterations` is 30 (below 40).

```roadmap
triggered: []
```