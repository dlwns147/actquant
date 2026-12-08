# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-07 16:45

## Now
- Method in use: kit 325f19f; PI on site gs15-nas (container 5db169831d83 on gs15, D-041): local GPUs 0-7, tf5 stack in
  the container, local processes; push via sj_key_2; Slurm via ssh ai_cluster_23 (jump chain in /root/.ssh/config).
- 12-09 04:5x the LOGIN-NODE session (Cursor claude pid 2840934, cwd /home1/.../actquant/search, still alive 06:xx)
  followed MOVE.md: partly rm -rf'd /NAS/SJ/actquant/{rloop,search_tf5} and recreated aqrl_main, killing this PI's 4
  executors (E-0050 exec_2, E-0051 exec_4, E-0044 exec_5, E-0038 exec_5). Owed: the user stops that session.
- Restore (D-041, "NAS 불안정, 천천히"): rloop-records cloned to /SSD/actquant_rloop/rloop_restore, merged with this
  site's 9a2ed54 (from the NAS recycle bin) -> copy to /NAS slowly; old partial folder kept as rloop.partial.
  search_tf5: re-clone branch search-tf5 (MOVE.md step 2), slowly.
- E-0050 FULL ENDED (8/8 rc 0, 22.1 GPU-h). PI re-score: "invalid" only for 2 aggregate-only rows; the registered
  kill row's value is met (4-bit greedy acc DIR-GGA upper95 -0.099; dir4 .050 vs gga4 .190); trace NLL dir4-gga4 +0.085
  (0/300 better); mech M1-M2 [-0.0008, +0.0002] unresolved. NOT FINAL: exec_2 re-issue -> re-score -> audit_1 -> close.
- To re-issue after the restore (briefs exist): E-0050 exec_2 (Sonnet), E-0051 exec_4, E-0044 exec_5, E-0038 exec_5 (Opus).
  MOVE.md task list also: E-0049 exec_4 re-issue; E-0052 superseded (no docker here, close abandoned); E-0045 gs14 FA2 ref
  (reachable via gs02 now); D-042/043 /SSD cleanup after runs (keep models/).
- Armed wait: none until the restore is in place; then session cron :17 + watch.py.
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
