# Executor: E-0109 exec_1 (GGA+PW at budgets 5 / 6 (3 optional): calibrate, run, compare) — quick

You implement and run one small experiment (experiments/E-0109/prereg.md), then stop. Fill experiments/E-0109/report.md ("## exec_1").
Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~40 min in all; detach
longer runs and hand over.
## Steps
1. GGA plans at nominal budget 5 and 6 (and 3 if cheap): experiments/E-0067/code/calib_gga.py is fixed at budget 4 (B_int = 4*768 - 8*32);
   copy it to E-0109/code with a --budget argument (same calibration data, seed, adjoints, DP; only the budget changes) and write
   plan files gga_plan_b{3,5,6}.pt / .json under /SSD/actquant_rloop/E-0109/ (gs15). Report each plan's mean bits per state value incl. pivots
   and the PW-queue bytes, i.e. bytes per sequence, with statecodecs.bytes_formula.
2. vLLM fake-quant arms K3G5 / K3G6 (/ K3G3): KV3 g128 + GGA@b + PW with the new plan. Extend E-0098's run98v / vllm98 through a NEW file
   or an env var for the plan path (never change existing arms). Codec oracle on 2 items: stored codes == statecodecs.fit_codes with that plan
   (or the known reduction-order differences only).
3. Production on free gs15 GPUs (one arm per GPU; GPU 3 is another user's): MATH e90 (200 items) and ZebraLogic (100 puzzles, E-0106 items,
   E-0108 run108z / score108z conventions), cap 16,384, sampler as exec_17. Reuse the existing K and K3S5 rows (E-0098 x17 prod for MATH e90,
   E-0108 zebra_prod) as the comparators.
4. Table: per arm, accuracy pooled and by A0 output-length bin (MATH: <4K, 4-8K, 8-16K, cap; Zebra: <10K, 10-13K, 13-16K, cap), cap rate,
   MB per sequence at the item's length; paired bootstrap vs K3S5 and vs K.
## Rules
Write only inside experiments/E-0109 (and new gs15 dirs /SSD/actquant_rloop/E-0109). Append launch / submitted / end lines to
experiments/E-0109/jobs.jsonl. Never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
