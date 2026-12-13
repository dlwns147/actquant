# Executor: E-0111 exec_6 (prereg LOCKED: finish rows, RULER-hard guardrail, the registered analysis and verdict)
Read experiments/E-0111/prereg.md (locked; accept_if binding) and report.md exec_1..exec_5. Append "## exec_6". Project root
/login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~45 min in all; detach if needed.
1. Rows: MATH 8-16K seeds 0-2 for K3S5, K2, PK, LS, LSP_pm are complete except the last LSP_pm k=2 shard (~10 min at 15:3x); the extra
   PK shards (prod2pk_r0 / r1) must be merged without duplicates. Verify every (arm, item, seed) exists exactly once.
2. RULER-hard guardrail as registered (8K / 16K / 32K, the registered arms, greedy, the per-length reservation in results/reservation.json):
   run it now if not run yet, one arm per free gs15 GPU (GPUs 0-6 are free; GPU 3 another user's).
3. The registered analysis only (analysis111 as locked: within-item seed average, external A0-screen adjustment, selection-aware whole-item
   bootstrap with the incumbent re-selected per draw, adjusted primary and unadjusted beside it), then apply the accept_if rule word for
   word and write the verdict line, the per-arm table (MATH 8-16K binding; MATH <8K and ZebraLogic secondary; RULER guardrail), per-arm
   failure types (capped / wrong), bytes at the reservation, and results/metrics.json + per_unit.jsonl for scripts/score.py.
4. Run `python scripts/score.py experiments/E-0111` and record its output.
Rules: write only in experiments/E-0111 and /SSD/actquant_rloop/E-0111; jobs lines to experiments/E-0111/jobs.jsonl; never edit files other
code imports or the locked prereg; never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
