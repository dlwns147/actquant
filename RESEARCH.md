# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-07 16:45

## Now
- HAND-OVER 12-09 03:2x: the PI moves to gs15 (inside aqrl_main, /NAS/SJ/actquant/rloop). Read MOVE.md first: arrival
  steps and the ordered task list. The login-node session stopped every call and helper; no Slurm job is queued.
- Method in use: kit f04f0d9 session mode; tf5 image actquant:tf5-gs15; old stack only on Slurm (later).
- Running on gs15 (left alone): E-0050 full shards s0..s7 in old per-run containers (results in
  /SSD/actquant_rloop/E-0050); E-0051 CPU unit test in container aqrl_E-0051_E-0051-unit3-cpu.
- Open, waiting for the gs15 PI: E-0052 (install single-container tools), E-0049 (byte-matched GGA, exec_4 to
  re-issue), E-0051 (smoke), E-0044 (smoke5), E-0045 (gs14 FA2 ref), E-0038 (re-measure on gs15), D-042 cleanup.
- 12-09 04:07 KST gs15 REBOOTED (kernel 6.8.0-147; uptime from 19:07 UTC): /NAS (CIFS) NOT mounted after the reboot,
  aqrl_main Exited (255), all 8 E-0050 shards had already ended Exit 0 (results in /SSD/actquant_rloop/E-0050);
  E-0051 unit3-cpu Exited 1. /NAS remounted by the user, aqrl_main restarted 04:2x (8 GPUs free).
- Armed wait: none (hand-over). Hourly cron and watch to be recreated on gs15.
- Open decisions: Q-001-3, Q-005, Q-007 model set (none blocks).

## Standing
- Goal: a frozen benchmark-free search metric / method for W + KV + ThinK-pruning allocation whose locked picks beat
  knapsack AND grid at equal memory on fresh items (CHARTER §1, §7). Budget 1500 GPU-h (112.5 measured), 64 / exp.
- Theses: T-1 what a benchmark-free metric must measure; T-2 why a structured allocation beats search at equal
  memory; T-3 do axis couplings / length reorder allocations; T-4 (proposed) hybrid / linear models.
- Claims: C-0073 supported (E-0021: archived grid overspends its caps); C-0142 supported (E-0042). Comparator state:
  grid vs knapsack tie at 5.155 / 5.762 (E-0023). Uniform draws never reach the knapsack (E-0022, kill of C-0038).

## Queue
- E-0051 (D-036/037/038): 3-bit HQQ-layout packing + kernels written (3.25 bits/code), CPU = fake bitwise; smoke
  waits for a free gs15 GPU (helper, 12 h) -> next call: GPU unit test, smoke score, full run.
- E-0044 feasibility for C-0144 (T-1): smoke pending on Slurm (old stack).
- E-0038 (C-0134 dependency-guided placement, T-2) — smoke, then 4 verdict tasks; outcome already kill (identical picks).

## Recent
- 12-09 · E-0049 win (feasibility): faithful GGA > uniform at equal bytes; C-0146 rival established.
- 12-08/09 · E-0048 done, audit pass but locked parity criteria not met (48/48); packed allowed only where E-0051 shows metric-level equivalence.
- 12-08 · E-0047 hold (feasibility): C-0145 parked, C-0146 needs a faithful GGA (E-0049).
- 12-08 · E-0046 done: gs15 lanes + tf5 image tar (engineering).
- 12-07 · E-0035 HOLD, audit fail (strict scorer 0/2048 = floor; parsed: rank corr 0.862, pick gain +0.78 pp [-4.98, +6.63]); C-0122 stays hypothesized.
- 12-07/08 · gates: idea board 0/21; batches 1-4: 0/2, 1/2 (C-0144), 2/2 (C-0145, C-0146), 0/2.
- 12-07 · kit move from the rloop engine (process/CHANGELOG.md).
