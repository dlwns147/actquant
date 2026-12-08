# Retro — iteration 35 (main thread, stage S2)

**Summary.** I read the process metrics (431 lines in `process/metrics.jsonl`), the engine-computed signals, the CHANGELOG, the directives, the ten most recent decision records and the knowledge ledger. The process verifies citations reliably and the two models seldom deadlock. Its main failure is on the output side. After 35 iterations, none of the 67 claims has been tested to "supported" or "refuted" by an audited experiment: 38 are still hypothesized, 15 observed, 9 open and 5 parked. Only 8.3 GPU-hours of the 1,500 GPU-hour cap have been used, while about 144M input tokens (≈$127) went to model calls. No roadmap trigger is met. I am fairly confident in this diagnosis because it comes from counts, not impressions.

## 1. What worked
- **Citation checks.** Every logged check verified: iteration 1 (8 of 8), 2 (8 of 8), 31 (4 of 4) and 34 (7 of 7). The 31-T10-S3 apply log also verified four arXiv references. I found no fabricated citations.
- **Low deadlock.** `round2_rate` is 0.2 and `disagree_rate` is 0.1. Only iteration 31 needed the tie-break rule (the cheapest uncertainty reduction).
- **The graveyard is enforced.** It holds 146 entries, and the PI's "knapsack is a baseline only" rule is encoded as `revive_if: never` (for example G-0142 to G-0145, the allocation-matched and part-swap ablations). I saw no revival in the recent decisions.

## 2. Waste
- **Audit and repair loops on experiments that later failed.** Each of E-0002, E-0003, E-0004 and E-0009 received three Codex execution audits, and E-0010, E-0011, E-0012, E-0015 and E-0016 received two each. The PI then had to declare E-0002 and E-0009 failed by directive. E-0012 also failed its decisive audit in iteration 41. The pre-execution stage should have caught these: the S6 preregistration and the ticket check passed designs that the execution audits repeatedly rejected.
- **Long repair calls with almost no output.** Three Claude `repair` calls on E-0003 and E-0004 lasted 2,684 s, 2,684 s and 1,569 s and produced only 422 to 3,147 output tokens each. Most of that wall-clock time was waiting, not work.
- **GPU budget left unused despite a directive.** The 12-03 directive says "use many GPUs in parallel". Spend is 0.55% of the cap. The two metric PoCs that did run, E-0011 (decision-subspace error, C-0039) and E-0012/15/16 (shuffle agreement, C-0042), did not meet their predictions. The cheap checks therefore worked as intended, but too few of them ran.
- **Claims pile up.** Iteration 31 alone added seven hypotheses (C-0057 to C-0063). No stage retires a hypothesis that has had no PoC within N iterations.

## 3. Failure patterns
- **Audits do not converge.** The same experiments failed two or three audit rounds. This suggests the executor fixes the specific findings rather than their root cause (executor bias), or that the prereg leaves room to interpret the analysis.
- **Agreement is close to automatic.** Of 18 logged decisions, 16 were agreed in one round. With no claim ever reaching a tested verdict, a high agreement rate is not evidence of quality.
- **Diagnostics crowd out the charter goal.** The PI had to step in three times (12-03 02:30, 03:45 and 06:45) to redirect work from verdict and mechanism diagnostics to new search metrics and methods. The prompts did not enforce that balance on their own.
- **Format repairs.** There were 4 in total (exec-report and brief tags). This is minor.

## 4. Directive conflicts
- **Parallel GPU use vs. the audit bottleneck.** The directive asks for "up to 3 PoCs per synthesis, many GPUs", but each PoC goes through two or three serial audit rounds and the queue shows 3 tickets in the inbox. The process cannot run at that breadth while audits fail this often.
- **"Analyze E-0011/E-0012 with tokens and logits"** (12-03 06:45) conflicts with E-0012's failed decisive audit, which by rule keeps C-0042's status unchanged. No rule covers how to analyze a refuted PoC whose audit failed.

## 5. Proposed changes
1. **Hard cap on audit rounds** (`gate/budget/rule`).
   - Problem: four experiments took three audit rounds each and two still failed.
   - Change: in `PROCESS.md`, a second execution-audit failure marks the experiment `failed`, which closes it, and routes the thread back to S6 with the audit findings attached. A third round is not allowed.
   - Risk: a nearly fixed experiment gets dropped.
   - Metric: mean audit rounds per experiment below 1.6, and fewer PI "accept as failed" directives.
2. **Prereg must pass a dry-run check before it is queued** (`gate/budget/rule`).
   - Problem: audits catch defects a single-item smoke run would expose. The 12-02 OOM and missing `no_grad` incident is an example.
   - Change: `ticket_check.md` requires an attached one-item smoke output (shapes, the decision-rule code path, and the output file) before a ticket may enter `queued`.
   - Risk: the extra step adds latency.
   - Metric: first-round audit pass rate.
3. **Hypothesis staleness rule** (`gate/budget/rule`).
   - Problem: 38 claims are stuck in "hypothesized".
   - Change: a claim with no queued PoC within 10 iterations of being added is moved to `parked`, with a `revive_if` condition.
   - Metric: the ratio of hypothesized to tested claims.
4. **Charter-goal quota in S2, S3 and S4** (`prompt-wording`).
   - Problem: the PI had to redirect toward metrics and methods three times.
   - Change: add to `S2_problem.md`, `S3_hypothesis.md` and `S4_solution.md`: "At least 3 of your candidates must be new search metrics or methods derived from a stated error-propagation model; label each candidate `metric/method` or `diagnostic`."
   - Metric: the share of new threads labelled metric/method.
5. **Timeout on repair calls** (`gate/budget/rule`, engine configuration).
   - Change: kill a repair call after 600 s and retry it once.
   - Metric: the maximum repair duration in seconds.

## 6. Roadmap check
I checked each deferred item's trigger against the engine's signal values and the inputs.
- **R1 (auto-applied retro prompt patches):** not met. The CHANGELOG has no entry that applied a retro proposal; the trigger needs at least 3.
- **R2 (prompt regression check by replay):** not met. `prompt_versions` is 6, which satisfies the first condition. However, the current prompt version has `late_kill_rate` = null and `fabrication_flags_per_review` = null, so the second condition ("worse than before the change") cannot be shown.
- **R3 (pairwise tournament for ranking):** not met. `round2_rate` is 0.2, below the 0.3 threshold. I found no evidence that top-ranked candidates were repeatedly killed at S5 while lower-ranked ones survived.
- **R4 (metric charts in the report):** not met. `metrics_lines` is 431 (the trigger is 2,000) and `iterations` is 35 (the trigger is 40).

```roadmap
triggered: []
```