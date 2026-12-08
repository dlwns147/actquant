# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-07 16:45

## Now
- Method in use: kit 325f19f; PI on site gs15-nas (container 5db169831d83 on gs15, D-041): local GPUs 0-7, tf5 stack in
  the container, local processes; no Slurm / docker / ssh key here -> records committed locally, GitHub push blocked
  (owed: ask the user for a push key; the template clone /NAS/SJ/ai-research-loop-kit is fetched elsewhere, read origin/main).
- Armed wait: watch.py --until next :17 + session cron hourly at :17 (dies with the session: recreate on restart).
- E-0050 FULL ENDED (8/8 rc 0, 22.1 GPU-h). PI re-score: verdict "invalid" only for 2 aggregate-only rows; the
  registered kill row's value is met (4-bit greedy acc DIR-GGA upper95 -0.099; dir4 .050 vs gga4 .190); trace NLL dir4-gga4
  +0.085 (0/300 items better); mech M1-M2 [-0.0008, +0.0002] unresolved. NOT FINAL: exec_2 (Sonnet) fixes the two rows
  + breakdown -> re-score -> Codex audit_1 -> close (kill C-0146 for DIR expected), then clean /SSD/actquant_rloop/E-0050.
- E-0051 exec_4 (Opus): unit3 check C failed (rc 1); fix, smoke, launch locally.
- E-0044 exec_5 (Opus): finish tf5 port + smoke -> status ready -> PI pre-launch check (Codex) -> launch.
- E-0038 exec_5 (Opus, waits for a call slot): tf5 port, both arms re-measured on gs15 -> smoke -> ready.
- E-0052 superseded by D-041 (no docker here): acceptance runs ended "abandoned"; close as abandoned next check.
- E-0045: L40S FA2 reference on gs14 unreachable from here (no key) -> blocked on the user.
- pids: process/calls_running.txt. Hourly check (D-015): last 04:50 (kit 325f19f applied: IS_SANDBOX=1). Next 05:17.
- Open decisions: Q-001-3, Q-005, Q-007 model set (none blocks).

## Standing
- Goal: a frozen benchmark-free search metric / method for W + KV + ThinK-pruning allocation whose locked picks beat
  knapsack AND grid at equal memory on fresh items (CHARTER §1, §7). Budget 1500 GPU-h (112.5 measured), 64 / exp.
- Theses: T-1 what a benchmark-free metric must measure; T-2 why a structured allocation beats search at equal
  memory; T-3 do axis couplings / length reorder allocations; T-4 (proposed) hybrid / linear models.
- Claims: C-0073 supported (E-0021: archived grid overspends its caps); C-0142 supported (E-0042). Comparator state:
  grid vs knapsack tie at 5.155 / 5.762 (E-0023). Uniform draws never reach the knapsack (E-0022, kill of C-0038).

## Queue
- E-0051 (D-036/037) packed vs fake on J / json_kv / NIAH + config ranking; K/V 2/3/4 bit, ThinK; exec_2 (Opus).
- E-0044 feasibility for C-0144 (T-1): smoke pending on Slurm (old stack).
- E-0038 (C-0134 dependency-guided placement, T-2) — smoke, then 4 verdict tasks; outcome already kill (identical picks).

## Recent
- 12-09 · E-0049 win (feasibility): faithful GGA > uniform at equal bytes; C-0146 rival established.
- 12-08 · E-0048 done: new KIVI packed kernel (fp32 logits) fixes the Qwen2.5 gap, faster, allowed in experiments.
- 12-08 · E-0047 hold (feasibility): C-0145 parked, C-0146 needs a faithful GGA (E-0049).
- 12-08 · E-0046 done: gs15 lanes + tf5 image tar (engineering).
- 12-07 · E-0035 HOLD, audit fail (strict scorer 0/2048 = floor; parsed: rank corr 0.862, pick gain +0.78 pp [-4.98, +6.63]); C-0122 stays hypothesized.
- 12-07/08 · gates: idea board 0/21; batches 1-4: 0/2, 1/2 (C-0144), 2/2 (C-0145, C-0146), 0/2.
- 12-07 · kit move from the rloop engine (process/CHANGELOG.md).
