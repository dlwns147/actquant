# E-0170 fin — collect and run the locked analysis (no new generation)
Plan step: user: "같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨"
Preflight: none — stored rows only, no generation path can fail
Basis: review process/consults/1220-0135
Already measured: all 12 MATH / ZebraLogic lines (quad, iid x 2 seeds) ended rc 0 (gs15 /SSD/actquant_rloop/E-0170/p3/jobs_remote.jsonl); the 2 RULER lines were stopped by the PI at the user's request (long-input deferred, process/goal_sources.md G-99). DB7 rows: E-0169's scoring ran in /SSD/actquant_rloop/E-0169/p4/score (NOT p3/score as p1.md's Continue says).
Analysis: the lock (results/lock/LOCK170.json) fixes arms, contrasts and margins; only collection and the run are missing. RULER enters as "not measured (deferred by the user)": the useful-gain flag is then decided on MATH and ZebraLogic only, and the report says so.
Derivation: none — a locked analysis, no new model
Stop if: rows short of 930 / 546 per seed for quad, iid or DB7, or a lock hash differs -> report, compute nothing.
Resources: none; writes 1 GB to /SSD/actquant_rloop/E-0170/p3, free 339 GB (df -h /SSD on gs15); gpu_h 0 of 14

Work (inside aqrl_main on gs15, same ssh line as p1):
1. Check lock hashes; `cd /SSD/actquant_rloop/E-0170 && source code/env170e.sh && python3 code/analysis170.py --selftest`.
2. `python3 code/collect170.py /SSD/actquant_rloop/E-0169/p4/score /SSD/actquant_rloop/E-0170/p3/score p3/rows170.jsonl p3/ruler170.jsonl --check`, then without --check (if the DB7 file names differ in p4/score, map them, record the mapping; change no locked file: put any adapter in code/fin/).
3. `python3 code/analysis170.py p3/rows170.jsonl p3/analysis170.json <empty ruler file>`; RULER fields "not measured (deferred, G-99)".
4. Report per task: quad − DB7 (primary), iid − DB7, quad − iid with item-clustered 95 % intervals, cap share and accuracy among finished items per arm, the flag (useful gain / no useful gain / unresolved), against the frozen prediction (quad +1-5 pp MATH, fewer caps) and the rival (±2 pp).
5. results/probes/fin.md (Answer first, commands after), results/fin/ copies, run lines in jobs.jsonl, `status: done`.
