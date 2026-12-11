# Round 8 brief (fresh session; raw data + the user's question and standards; no conclusions from Claude)
User's question (verbatim): "is it impossible to use benchmark free metrics?"
Meaning: a search metric computed without any benchmark data (no verdict tasks, no benchmark-family accuracy, no labels from benchmarks) that orders feasible mixed-precision configurations (per-linear W bits, per-layer K/V bits + groups, ThinK pruning) at equal memory by downstream benchmark quality.

Setup: Qwen3-8B; 10 memory budgets 4.548..6.368 GiB. The current benchmark-free metric J = JSD to FP16 on 16 gov_report documents (answer-phase window). Verdict = HELMET (json_kv, 4 kilt RAG, msmarco rerank, 4 icl) + LongBench-16K (qasper, trec, triviaqa, samsum, qmsum, multi_news, lcc, repobench-p).
User's binding rules: benchmark-agnostic search; no verdict data in calibration or selection; no heuristics / hand-tuned constants; one procedure for every model and length; judge with all budgets, tasks, generated tokens and logits.

Raw data (read yourself):
- search/save/rule/all_budget_task_tokens.json ; search/save/tail/Qwen3-8B_verdict.jsonl ; search/tests/analysis/verdict_len.py
- search/save/rule/panel_rows.json (40 configs at 4 budgets with full verdicts) ; /login2-data/leesangjun/out/actquant/cpu/ptrust_1686457.out (panel per family, ln J)
- search/save/logit/Qwen3-8B_a.jsonl (teacher-forced gold log-prob per item: fp16, s0le:0, finals:1 = knapsack at 4.548)
- per-example generations under search/save/awq_table/2611231600_Qwen3-8B_*_s0le/ and 2611101700_*_finals/ (m_helmet200_a100, m_lb16k_a100)

Task:
1. Answer with an argument, not an opinion: under what conditions is a benchmark-free metric possible or impossible IN PRINCIPLE (information theory / decision theory / identifiability: e.g. when the benchmark utility is or is not a functional of quantities observable without benchmarks), and which of those conditions hold here according to the data. Give a numeric, checkable criterion.
2. If possible: one concrete benchmark-free metric that is not a JSD/KL variant on generic text, in the 5-part format (Observation, Research Gap, Hypothesis, Falsification, Minimal PoC) with a numeric prediction committed now. If impossible: the precise weakest extra information that would make it possible, and what claim the project can still make.
3. Cite recent work (2024-2026, arXiv ids).
4. RED TEAM (mandatory, "agree" not allowed): the strongest case against your own answer.
Do not read sbatch/, ~/.ssh, ~/.claude, ~/.codex/auth.json, any PROJECT*.md (including backups), or any twin/codex/*claude* file.
