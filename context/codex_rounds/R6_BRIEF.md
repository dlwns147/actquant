# Round 6 brief (fresh session; raw data + the user's standards only; no conclusions from Claude)

User's standards (verbatim): "suggest and test novel solutions or methods ... based on theoretical or mathmatical background over grid search and knapsack search ...: efficient and effective search methods / search metrics (excluding J variants) in W/KV/metric 3D (or more) search space how can we lead to better benchmarks results than the above baselines ... check related (recent) research ... don't suggest heuristic, easy or incremental things; don't see the results only with accuracy, analyze the results with tokens, logits or other every clues ... Observation, Research Gap, Hypothesis, Falsification, Minimal PoC".

Setting: Qwen3-8B, per-linear W bits {2,3,4} AWQ g128, per-layer K/V bits {2,3,4} with group sizes, ThinK channel pruning; memory budgets 4.548..6.368 GiB (10). Current search metric J = JSD to FP16 on 16 gov_report documents (answer-phase window). Search picks = s0le; knapsack baseline = finals rows 2b+1.
Calibration data must never include the verdict tasks below (no verdict data in calibration); the search must be benchmark-agnostic.

Raw data to read yourself (do not trust any summary):
- search/save/rule/all_budget_task_tokens.json  (per budget x 18 tasks, paired s0le vs knapsack, tokens, output types)
- search/save/tail/Qwen3-8B_verdict.jsonl and search/tests/analysis/verdict_len.py (arms, tasks, J values)
- search/save/logit/Qwen3-8B_a.jsonl (teacher-forced gold log-prob / first-token margin per item; fp16, s0le:0, more rows arriving)
- per-example generations: search/save/awq_table/2611231600_Qwen3-8B_*_s0le/m_helmet200_a100/, .../m_lb16k_a100/ and the finals dir 2611101700_*_finals

Closed (do not re-propose; a different mechanism is fine): any J variant (other corpora/windows/weights of JSD/KL), tangent/Jacobian preservation of Norm+MLP, rule-induction oracle probes (symbolic Boolean, semantic lexicon), SwiGLU even-part score, RoPE distance-variance score, extreme-value headroom stopping rule, bit-space medoid pick, Group-DRO/minimax/multi-proxy empirical Bayes, selection-only variants, anything seeded from or derived from the knapsack, additivity/decomposition/rate-distortion/Lagrangian analyses.

Task:
1. Write 2-3 proposals in the 5-part format. At least one must be a search METRIC (not J) and say what quantity it measures, why theory says it should order within-budget configs by benchmark outcome, and what makes it computable without verdict data.
2. For each, a numeric prediction committed now, and the falsifier.
3. RED TEAM section (mandatory, "agree" not allowed): the strongest case that the current yardstick (8-family macro, s0le-vs-knapsack pairs, HELMET-50/200 + LongBench-16K) is the wrong way to judge a metric, and the yardstick you would use instead.
Cite recent papers (2025-2026) with arXiv ids for novelty. Do not read sbatch/, ~/.ssh, ~/.claude, ~/.codex/auth.json, or PROJECT.md.
