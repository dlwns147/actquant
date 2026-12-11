# Round 9 brief (fresh session; raw data + the user's question and standards; no conclusions from Claude)
User's question (verbatim): "so what? should we keep finding more efficient and effective metrics? how should we find?"
Setup: Qwen3-8B mixed precision (per-linear W bits {2,3,4} AWQ, per-layer K/V bits + groups, ThinK pruning), 10 memory budgets 4.548..6.368 GiB.
Current search metric J = JSD to FP16 on 16 gov_report docs. Verdict = HELMET (json_kv, 4 kilt RAG, msmarco rerank, 4 icl) + LongBench-16K (8 tasks), 8 families equal weight.
Fact you may use: about 25 alternative benchmark-free readings were tested in this project and failed to order equal-memory configs better than J:
other JSD/KL/CE forms, tail and power means, flip rate, Bayes risk, free-running divergence (first divergence, own-text, answer flip, text similarity),
self-generated QA, context-response swap, tangent/Jacobian preservation, rule-induction oracle probes, SwiGLU even-part and RoPE distance-variance
structural scores, attention-output error, calibration-family price models (ridge / DRO / multi-proxy).
Binding user rules: benchmark-agnostic search; no verdict data in calibration or selection; no heuristics or hand-tuned constants; one procedure
for every model and length; judge with all budgets, all tasks, generated tokens and logits; don't suggest easy or incremental things.
Raw data (read yourself): search/save/rule/all_budget_task_tokens.json ; search/save/tail/Qwen3-8B_verdict.jsonl ; search/tests/analysis/verdict_len.py ;
search/save/rule/panel_rows.json ; /login2-data/leesangjun/out/actquant/cpu/ptrust_1686457.out ; /login2-data/leesangjun/out/actquant/cpu/orank_1686655.out ; search/save/logit/Qwen3-8B_a.jsonl
Task: (1) a decision, with an argument from the data and from decision theory (value of information / power), on whether to keep searching for metrics,
and what would make that search winnable; (2) HOW to find metrics: a process, not a list of readings, that would have avoided ~25 failures; one concrete
first step in Observation / Research Gap / Hypothesis / Falsification / Minimal PoC form with a numeric prediction committed now; (3) recent related
work (2024-2026, arXiv ids) on proxy-metric discovery / validation; (4) RED TEAM against your own answer (mandatory, "agree" not allowed).
Do not read sbatch/, ~/.ssh, ~/.claude, ~/.codex/auth.json, any PROJECT*.md (including backups), or any twin/codex/*claude* file.
