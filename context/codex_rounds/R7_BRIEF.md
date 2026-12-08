# Round 7 brief (fresh session; raw data + the user's question and standards; no conclusions from Claude)

User's question (verbatim): "if the metric problems not solved how should we believe search reaults and how should we select?"

Context you need (facts of setup, not conclusions): Qwen3-8B; per-linear W bits {2,3,4} AWQ g128, per-layer K/V bits {2,3,4} + group sizes, ThinK pruning; 10 memory budgets 4.548..6.368 GiB. Search metric J = JSD to FP16 on 16 gov_report documents; stage-2 search 50 x 200 picks the lowest-J config under each budget (s0le). Baselines: knapsack (MCKP on per-layer sensitivities; finals rows 2b+1), grid. Verdict = HELMET (json_kv, 4 kilt RAG, msmarco rerank, 4 icl) + LongBench-16K (qasper, trec, triviaqa, samsum, qmsum, multi_news, lcc, repobench-p).

User's standing rules that bind any answer: the search must be benchmark-agnostic; verdict tasks may never be used for calibration, selection or tuning; the knapsack is a baseline only (never seed or derive our method from it); no heuristics or hand-tuned constants; judge with all budgets, all tasks, generated tokens and logits, never the averaged score alone; one procedure for every model and length.

Raw data (read yourself, do not trust summaries):
- search/save/rule/all_budget_task_tokens.json ; search/save/tail/Qwen3-8B_verdict.jsonl ; search/tests/analysis/verdict_len.py
- search/save/rule/panel_rows.json (40 configs at 4 budgets that have full verdicts) ; search/save/logit/Qwen3-8B_a.jsonl
- stage-2 archives: search/save/awq_table/bo3/ and the s0le dir search/save/awq_table/2611231600_Qwen3-8B_*_s0le (archs.csv)

Task:
1. Answer the question in two parts: (A) what, exactly and measurably, a search result can be trusted for when the metric does not order near-optimal configs; (B) a selection procedure that is principled (decision theory / statistics), respects the rules above, and says what it does when candidates are indistinguishable. Use the 5-part format (Observation, Research Gap, Hypothesis, Falsification, Minimal PoC) for any new procedure, with a numeric prediction committed now.
2. Cite recent work (2024-2026, arXiv ids) on selection under proxy misspecification / winner's curse / model selection with unreliable validation.
3. RED TEAM (mandatory, "agree" not allowed): the strongest argument that the question's premise is wrong or that your own answer fails.
Do not read sbatch/, ~/.ssh, ~/.claude, ~/.codex/auth.json, PROJECT.md or any twin/codex/*claude* file.
