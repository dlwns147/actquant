# Retro, iteration 10 (written by Claude)

**Summary.** Over 10 iterations the loop spent about $31.7 and 32.6M input tokens and **0 GPU-hours**. All seven threads are verdict or mechanism diagnostics. None tests a new search metric or search method, which is what CHARTER §1 asks for. In all 20 logged blind reviews, the reviewer preferred its own answer. Synthesis rejections were applied anyway three times. I am fairly confident about these process problems because they come straight from `process/metrics.jsonl` and `STATE.yaml`. I am less sure of the fixes. No roadmap trigger is met.

## 1. What worked
- **Citations:** 17 of 17 checked citations were verified (iterations 1, 2 and 3). No fabrication flags were raised in any review.
- **Early infeasibility finding:** E-0001 (the 0-GPU-h audit of fresh items and power, iterations 1–2) found early that LongBench-16K, msmarco and TREC have no fresh items. That fed the PI's 12-03 decision to use a "fresh six-task" verdict, before any GPU was spent on an untestable success criterion.
- **Parallel threads:** after engine 0.8.0, iterations 5, 7, 9 and 10 ran as parallel threads (T01, T03, T05, T06) and each reached S7 (execute) in one round.

## 2. Waste
- **Diagnostics only, no GPU work.** Ten iterations produced zero GPU-hours and no metric or method PoC. Every thread (T01–T06) is a diagnostic, even though the 12-03 directives ask for several competing metric/method hypotheses, each with a GPU PoC. S3 (hypothesis, iteration 3) should have caught this. Its prompt asks for hypotheses but does not require that some of them be search metrics or search methods.
- **T06 should have been stopped at S1.** T06 (C-0034, "lower key bits predicts json_kv retrieval loss") went to S7 at 02:26. The PI then called C-0034 "a monotone heuristic, not a metric" at 02:30. CHARTER §3 already excludes heuristic ideas, so the S1 review could have stopped it on charter grounds alone.
- **Claude's token use.** Claude's calls read 0.8–4.1M input tokens each. Codex's read 0.12–0.38M. A single Claude independent call cost $3.17 (iteration 1). Much of that is likely re-reading `context/codex_rounds/` (about 50 files). That is my inference; per-file reads are not logged.

## 3. Failure patterns
- **Self-preference in every review.** `self_preference: true` holds in 20 of 20 reviews (iterations 1–10). Blind labelling is not separating the authors, or the preference field means nothing.
- **Lopsided fatal flags.** Codex flagged 21 fatal flaws in Claude's answers; Claude flagged 3 in Codex's. Either Claude's answers really are weaker, or Claude reviews too softly. We don't know yet which. The cheapest check is for the PI to adjudicate the fatal flags from iterations 4 and 7.
- **The synthesis gate is bypassed.** Synthesis was "rejected twice by codex; applied anyway" in iterations 2, 8 (T04) and 10 (T06). In iteration 10 that let a locked prereg, E-0005, through even though the other model objected to it.
- **No disagreement measured.** The disagree rate and round-2 rate are both 0.0, while fatal flags are high. The final votes agree even when reviews and syntheses disagree, so the vote is not surfacing the conflict.

## 4. Directive conflicts
- **Metric/method threads (12-03 02:30).** The directive requires at least three mathematically derived metric/method threads. The engine cannot satisfy it while the stalled main thread sits at S1 and the other threads are all diagnostics, because nothing sends main to S3.
- **C-0034 vs E-0005.** The directive says C-0034 "must be restated as a derived quantity or dropped". E-0005, which tests it, is locked and active at S7. The process has no route to un-lock a preregistration because of a directive that came after it.

## 5. Proposed changes

| # | Type | Problem (evidence) | Exact change | Risk | Metric that shows it worked |
|---|---|---|---|---|---|
| P1 | gate/budget/rule | No metric/method work in 10 iterations (§2) | `decide.md` and the engine guard: S3/S4 decisions are rejected unless at least 3 new threads target a search metric or search method, each with a GPU PoC of 64 GPU-h or less | Rushed PoCs | Number of metric/method threads ≥ 3, and GPU-h used > 0, by iteration 15 |
| P2 | gate/budget/rule | Synthesis rejected twice but applied anyway (iterations 2, 8, 10) | After a second rejection, the synthesis is not applied. The thread is held for the PI, not passed to S7. | Thread stalls while waiting for the PI | Count of "applied anyway" events = 0 |
| P3 | prompt-wording | Self-preference in 20 of 20 reviews | `review.md`: before writing `preferred`, list each answer's single strongest falsifiable claim and state which survives better; a tie is allowed | Small | Self-preference rate < 0.7 over the next 10 reviews |
| P4 | prompt-wording | Fatal flags 21 vs 3 (§3) | `review.md`: "Before finishing, name the one flaw in the other answer that would most likely kill it at S8 (analysis), or state why none exists." | More nitpicks | Fatal-flag ratio closer to balanced, checked by PI adjudication |
| P5 | prompt-wording | A heuristic reached S7 (T06) | `S1_diagnose.md` and `S3_hypothesis.md`: each hypothesis must state the derived quantity it computes, and must state why it is not a monotone bit-count or a hand-set threshold | Small | No PI "heuristic" rejection after S1 |
| P6 | gate/budget/rule | Locked E-0005 conflicts with a later directive | Allow a directive to suspend a locked prereg, with the suspension logged in CHANGELOG | Could be used to escape a prereg | Number of directive–prereg conflicts left open |
| P7 | prompt-wording | Claude reads ~10× more input tokens than Codex | `_common.md`: read `context/codex_rounds/` only when a specific round ID is needed | Missing context | Median Claude input tokens per call < 1.5M |

## 6. Roadmap check
- **R1 (auto-apply reviewed retro patches):** not triggered. `process/CHANGELOG.md` has 0 entries that applied a retro proposal; the trigger needs 3.
- **R2 (prompt regression replay):** not triggered. `prompt_versions = 2` meets the first condition, but `late_kill_rate` is null in both versions and `fabrication_flags_per_review` is 0.0 in both, so nothing got worse after the prompt change.
- **R3 (pairwise tournament):** not triggered. `round2_rate = 0.0`, below the 0.3 trigger, and no S5 kills of top-ranked candidates are recorded.
- **R4 (metric charts in the report):** not triggered. `metrics_lines = 142`, below 2000, and `iterations = 10`, below 40.

```roadmap
triggered: []
```