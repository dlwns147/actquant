# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 07:25 KST

## Now
- Method in use: kit 37609d5; site gs15-nas (container 163f1ef530de, Cursor session; /SSD/actquant -> /SSD/actquant_rloop/work
  symlink = same checkout). Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh.
- User 12-09 (D-047; §1 main topic): continue here, hourly check + kit pull, keep GPUs busy with gated ideas; **hybrid-model
  W/KV quantization is the main interest** -> T-4 active and first (Q-005 closed). Reply owed: none beyond this turn.
- 07:0x KST: the earlier executors had died (container restart). All three had reached `ready`; launch_1 checks
  (Codex) all ok_to_launch: false -> fix rounds running: E-0051 exec_6 (Opus, GPUs 0,1), E-0044 exec_7 (Opus, GPUs
  2,3,4), E-0038 launch_2 false (HELMET absent, complete-window objective, JSD floor) -> exec_8 (Sonnet, GPU 5). When each ends: cresult + report.md; `ready` -> launch_2 check -> launch.
- User 12-09 (CHARTER §2a): Transformer side = an efficient, effective score per benchmark first (T-1), search method
  built on it. Answered 12-09: benchmark-free not required; score must reflect what drives each benchmark.
- User 12-09 (CHARTER §2a): hybrid dev model Qwen3.5-2B at /SSD/huggingface/Qwen/Qwen3.5-2B (D-051: models go to /SSD/huggingface;
  move Qwen3.5-4B / Llama from /SSD/actquant_rloop/models after E-0049/E-0051 end);
  hybrid baselines = related work: Codex reader scouts/261208-2229-hybrid-baselines -> propose the comparator set to the user.
- Lanes 22:23 UTC: GPUs 0-5 idle but held by the fix-round executors (their smokes); idle order (a)-(c) empty, (d) done:
  batch 3t3O ended (3 candidates) -> Codex gate running; prGv Codex gate: K1 (calibration) PARK strong, K3 (horizon state
  bits, T-4) PARK strong, K2 REJECT -> Claude gate running on K1, K3; PARK both -> feasibility checks fill GPUs.
- T-4: E-0049 exec_5 (Opus, GPUs 6,7) = re-issue of exec_4 (byte-matched GGA arm after audit_2 fail) -> rescore,
  audit_3. Scout batch scouts/261208-2204-3t3O (hybrid W / KV / state areas, §1 main topic): litread -> scouts -> gate.
  Batch prGv: Codex gate running on 3 Claude candidates (K? = horizon-dependent state bits, T-4) -> Claude gate on
  strong / moderate -> dispositions. Old hypothesized claims (C-0042..C-0140): no new input from E-0049/50, not re-gated.
- D-049: GPU + result checks every <=30 min (probe site_status.gs15-nas.sh: free GPU = idle lane, 10 min). Armed wait: watch.py --until 22:45 UTC; full hourly check 23:05 (kit pull,
  history, git push of rloop-records from this clone). Open decisions: Q-001-3, Q-007.

## Standing
- Goal: a frozen search metric (per-benchmark mechanism) / method for W + KV + ThinK-pruning allocation whose locked picks beat
  knapsack AND grid at equal memory on fresh items (CHARTER §1, §7). Budget 1500 GPU-h (112.5 measured), 64 / exp.
- Theses: T-1 what a search metric must measure per benchmark; T-2 why a structured allocation beats search at equal
  memory; T-3 do axis couplings / length reorder allocations; T-4 (proposed) hybrid / linear models.
- Claims: C-0073 supported (E-0021: archived grid overspends its caps); C-0142 supported (E-0042). Comparator state:
  grid vs knapsack tie at 5.155 / 5.762 (E-0023). Uniform draws never reach the knapsack (E-0022, kill of C-0038).

## Queue
- E-0051 (D-036/037/038): 3-bit HQQ-layout packing + kernels written (3.25 bits/code), CPU = fake bitwise; smoke
  waits for a free gs15 GPU (helper, 12 h) -> next call: GPU unit test, smoke score, full run.
- E-0044 feasibility for C-0144 (T-1): smoke pending on Slurm (old stack).
- E-0038 (C-0134 dependency-guided placement, T-2) — smoke, then 4 verdict tasks; outcome already kill (identical picks).

## Recent
- 12-09 · CHARTER §1 main topic: hybrid W/KV (user); T-4 active. Kit -> 37609d5. E-0052 abandoned.
- 12-09 · E-0050 KILL (audit pass): DIR allocation loses to GGA at equal bytes (4-bit acc -14 pp [-18,-10]); C-0146 refuted (G-0165).
- 12-09 · E-0049 win (feasibility): faithful GGA > uniform at equal bytes; C-0146 rival established.
- 12-08/09 · E-0048 done, audit pass but locked parity criteria not met (48/48); packed allowed only where E-0051 shows metric-level equivalence.
- 12-08 · E-0047 hold (feasibility): C-0145 parked, C-0146 needs a faithful GGA (E-0049).
- 12-08 · E-0046 done: gs15 lanes + tf5 image tar (engineering).
- 12-07 · E-0035 HOLD, audit fail (strict scorer 0/2048 = floor; parsed: rank corr 0.862, pick gain +0.78 pp [-4.98, +6.63]); C-0122 stays hypothesized.
- 12-07/08 · gates: idea board 0/21; batches 1-4: 0/2, 1/2 (C-0144), 2/2 (C-0145, C-0146), 0/2.
- 12-07 · kit move from the rloop engine (process/CHANGELOG.md).
