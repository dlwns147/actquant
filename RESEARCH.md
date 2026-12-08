# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-07 16:45

## Now
- Method in use: kit 325f19f; site gs15-nas (container 163f1ef530de, was 5db169831d83): records + tf5 code on the LOCAL
  SSD /SSD/actquant_rloop/work/{rloop,search_tf5} (git clones, D-045); /NAS copies stale. Push via sj_key_2; Slurm via
  ssh ai_cluster_23. Codex via /root/bin/codex wrapper (bwrap cannot run in the container; kit issue owed: issue.py hung).
  Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6.
- 04:5x the login-node session rm -rf'd part of /NAS/SJ/actquant/{rloop,search_tf5} and killed 4 executors; restored
  from git (rloop-records 7cc6ae1 + this site's 9a2ed54 -> ff8aeb9) + the killed calls' files. User: ignore Slurm side.
- E-0050: exec_2 done; score.py -> KILL, problems [], lock_ok (4-bit greedy acc DIR-GGA -0.14 [-0.18,-0.10]). Codex
  audit_1 running -> close (C-0146 DIR refuted, graveyard), clean /SSD/actquant_rloop/E-0050 (D-042).
- Executors (continue after kill, SSD paths): E-0051 exec_5, E-0044 exec_6, E-0038 exec_6 (Opus) -> smoke -> ready ->
  PI pre-launch check (Codex launch_check) -> launch.
- Scout batch scouts/261208-2127-prGv running (D-046): literature reader -> codex=literature / claude=observations ->
  then value gate (Codex, Claude) -> adopted -> prereg + review -> run on idle GPUs.
- Owed: E-0049 exec_4 re-issue (MOVE.md task 3); E-0052 close abandoned; E-0045 gs14 FA2 ref (via gs02).
- Armed wait: session cron :17 + watch.py. Open decisions: Q-001-3, Q-005, Q-007 model set (none blocks).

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
