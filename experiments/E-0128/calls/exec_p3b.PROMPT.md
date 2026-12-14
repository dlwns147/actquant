# Executor: E-0128 probe p3b (DP PoC end to end; no verdict)
Read experiments/E-0128/prereg.md (bullets from D-104 on; the last = this probe), report.md "## probe p3" (dp128 / unit128 / addit128 and the exact commands), "## probe p1" (enc128, eval128, strat40 subset, ka128), "## probe p2" if present (fast128 and its fidelity), experiments/E-0121/report.md (runner run121 / acc rows of K3-fp32, S20/S30, PK; cap rules), experiments/E-0125/report.md (fast path run125, E125_FQ=1).
User D-106: NSGA later; DP-based PoC now. p1's NSGA helper is stopped; do not restart it.
Steps:
1. Evaluator choice: if p2's report shows fast128 passing (Spearman >= 0.95 and same per-cap argmin), use it. Else, if p2 is still running, do step 4's tooling first, then poll p2's report (waits <= 10 min each) up to ~60 min; if still nothing or p2 failed, use eval128 decode replay on the strat40 traces (state it).
2. v1 costs: the 513 single-unit plans (unit128 mk), evaluated in one loaded model per GPU, over every free gs15 GPU (never 3 / 6; 7 only if free) and Slurm RTXPro6000 after a bit-equal known-answer; then dp128 front v1.
3. Additivity: 20-30 front-v1 points spread over (f2, f3), measured with the same evaluator; Spearman / Kendall predicted vs measured; any measured plan (E-0124, E-0118 p6) dominating the front.
4. Picks: lookup at M 96/128/160/192, L 16K (and the L fix E-0124 used at 96), B 1 -> plan json -> runner plan (enc128 -> run121 / run125 format; byte ledger checked against the runner's ledger). Accuracy: 120 dev items (E-0118 items/pilot118.json) x 3 seeds, MATH cap 16K, E-0125 fast path (E125_FQ=1 run125.py), gs15 RTX PRO 6000; compare with K3-fp32, S20/S30, PK rows at the same caps (E-0121 p1/p1d; same seeds; say if any row came from another path). Paired differences with SE.
report.md "## probe p3b" (Korean, facts only, tables, GPU-h). Budget <= 24 GPU-h. A helper (`bg`) carries long queues; end the call with status running + eta when the queue outlives it.
GPU: gs15 free GPUs as they free (E-0121 p1d holds 1,2,4 to ~03:00; E-0122 waits for 2,4 — E-0128 goes first, write this in jobs.jsonl); Slurm RTXPro6000 after a bit-equal known-answer. Launch + eta lines in experiments/E-0128/jobs.jsonl (run ids E-0128-p3b-*). Foreground waits <= 10 min, ~90 min per call.
Write only in experiments/E-0128, gs15 /SSD/actquant_rloop/E-0128, /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128.
Rules: never run sacct, pkill -f / pgrep -f, find /; kill only exact PIDs / Slurm ids you started; never read HF_TOKEN (grep -v HF_TOKEN), ~/.ssh, ~/.claude, ~/.codex/auth.json. No docker prune.
- Korean, plain words (D-050, D-075); never wait for the user (D-052). Clean temp files.

## Continuation 2 (12-15 04:0x, PI)
- Evaluator: token-level fast128, gt 140000, launched via `docker exec aqrl_main` (p2 report "다음 호출이 할 일"), taken provisionally (prereg last bullet). User D-108: NO decode replay anywhere (no eval128, no fallback); if fast128 cannot run, stop with the reason.
- GPU: gs15 GPU 1 is reserved for E-0128 from now (E-0122 moved to 2,4); also GPU 0/5 when E-0124's single job frees one; Slurm RTXPro6000 after a bit-equal fast128 known-answer (A0 -> 0 and 3 plans equal to the gs15 values).
- Then steps 2-4 of this brief (513 unit costs -> dp128 front v1 -> additivity on 20-30 points -> picks at 96/128/160/192 x 16K -> accuracy vs E-0121 p1d best cells on the p1d runner path). Also hand the v1 costs to p3d (results/costs_v1.npz).
