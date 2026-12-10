# Candidates (batch 261210-0306-pi-dense2-OKSr; order random; source hidden)

## K1
- title: On the same problems, does the W + KV allocation picked from short answers lose accuracy when the dense model reasons at length?
- frontier_row: goal 2 rows 2 and 5; goal 3 open point (per-task ranking within one memory cap)
- new_since_rejection: PI-17's defects are fixed. (1) Task is held constant: the same MATH problems, answered without thinking (short) and with thinking (long). (2) The estimand is regret on held-out problems, so a size change without a changed winner cannot win. (3) Against C-0096 / G-0141 (task-specific picks lost to the common pick on held-out items): here the factor is generation regime within one task, and the same held-out test is the verdict.
- root_question: Every dense allocation in this project was selected and judged on short outputs. In long generation the same bytes are read thousands of times, so W bits and KV bits may be worth different amounts. Is the short-regime winner at a fixed total-memory cap still the winner when the same problems are solved by long reasoning?
- contribution: Win: short-answer selection (which knapsack and grid rest on) leaves accuracy on the table for reasoning, so searching on long generation is worth its cost and can beat both baselines there. Loss with a tight bound: cheap short evaluation suffices for the tested pool and cap; all dense short-answer verdicts transfer.
- source_type: pi (user 2026-12-10; Codex gate's stated open question on PI-17; E-0076 observation)
- thesis: T-1 / T-3
- hypothesis: on Qwen3-8B, over 8 equal-cap W/KV configurations spanning KV-heavy to W-heavy trades (knapsack and grid picks included), the pick by thinking accuracy on selection problems beats the pick by non-thinking accuracy by >= .05 on held-out problems in thinking mode.
- rival: (a) one ranking: both regimes pick the same or statistically tied configurations, regret <= .02; (b) selection noise: the long pick is a lucky draw and regresses on held-out problems.
- estimand: held-out thinking accuracy, long-regime pick minus short-regime pick, paired; memory cap = total of weights + KV at the 16K-token generation peak, identical for all 8. Accuracy, cap rate and accuracy among jointly finished runs reported apart, so a completion-only effect is visible.
- poc: Qwen3-8B, AWQ table (clip_asym), KIVI KV; 8 configurations fixed before any run from E-0062's pool rules; selection 150 MATH problems x 2 regimes; held out 300 other problems x 2 picks (plus knapsack and grid) in thinking mode, 16K cap. MATH-500 not touched. If the two regimes pick the same configuration, the answer is (a) and the held-out stage is skipped.
- win_kill: Win: regret >= .05 with lower 95% > 0. Kill: same pick, or upper 95% < .05.
- cost: ~14 GPU-h for selection, ~8 GPU-h held out (timed first; stop if selection exceeds 20).
