# Executor: E-0111 exec_5 (precision probe from seeds 0 / 1 -> lock decision; speed up the PK arm)
Read experiments/E-0111/prereg.md (accept_if binding; Revisions 2-4) and report.md (exec_1..exec_4 and the PI note of 12:3x). Append "## exec_5".
Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~35 min in all.
State (14:3x): seeds 0 / 1 on the 556 MATH 8-16K items: K2, K3S5, LS complete; LSP_pm ~done (prod2 + prod2e1); PK at 1042 / 2172 rows.
Seed 2 shards running. gs15 GPUs 1 and 2 are free.
1. PK: split its remaining seed-0/1 items into shards on GPUs 1 and 2 (separate output files, resume-safe; no two processes on one file).
2. As soon as LS and LSP_pm seeds 0 / 1 are complete (PK not needed for this): the PI's lock rule. Measured within-item seed correlation, then
   the adjusted (external A0-screen coefficient) and unadjusted selection-aware 95% half-widths of each switch policy vs the best of its
   comparison set as the accept_if defines it, projected to 3 seeds and to the final n. DO NOT report or look at the contest's point
   estimates for the decision; only the variance terms. Write the two half-widths and the rule's outcome (both <= 0.04 -> lock; else report
   the reachable half-width) in the report, and if lock: write experiments/E-0111/prereg.lock (sha256 of prereg.md) as PROCESS.md says.
Rules: write only in experiments/E-0111 and /SSD/actquant_rloop/E-0111; jobs lines to experiments/E-0111/jobs.jsonl; never edit files other
code imports; never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
