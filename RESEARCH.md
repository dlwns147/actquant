# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-07 16:45

## Now
- Method in use: kit 8805e9e session mode (sites.md, memory.md, CHARTER 2a). Images (D-026): ONE tf5 image built once and saved as a tar
  (/home/leesangjun/images, symlink in /home1/leesangjun like actquant_260518.tar), loaded on Slurm nodes and gs15;
  old stack only on Slurm (actquant_260518.tar) for E-0038 / E-0044 and E-0045's reference (D-027: new stack first).
- Owed: user answers (old home files; Q-007 model set).
- Armed wait: watch.py --until 01:00 + session cron 1f2ef799 hourly at :17 (dies with the session: recreate on restart).
- VENUE (D-039/040): Slurm in maintenance -> everything on gs15 inside ONE container aqrl_main (E-0052 Sonnet
  rewrites tools/gs15 for it); 19 pending Slurm jobs cancelled 12-09 (never started; end lines written).
- E-0038 (C-0134, T-2): audit_1 D -> rerank fix; remaining steps move to gs15 tf5 with BOTH arms re-measured there
  (objective + 6-task verdict on one platform) -> exec after E-0050 frees GPUs (prereg deviation recorded).
- E-0044 (C-0144 feasibility): prereg rev 6 (gs15 aqrl_main, tf5 port) -> exec_4 (Opus) port + smoke + full.
- E-0045 (tf5 port): gs15 long-ctx grid finalized: 56/56 runs no OOM, 0 math calls, linear memory 14/14 (128K packed
  decode peak 16.7 GiB vs fp 33 GiB; packed decode 2.6x faster). D-034 fixes (Q-004 mask, Q-006 YaRN) in search_tf5,
  7/7 CPU tests; old-stack Llama ROPE_YARN=N ran factor 1.0 (fixed on tf5). Chunked-prefill gap = KIVI semantics (later
  chunks read 2-bit history; chunked fp = full fp, chunked fake with no prefill quantization = fp; old stack same gap),
  not a port bug. L40S FA2 reference -> gs14 (D-033 / D-040), then close.
- E-0046 CLOSED (done): tools/gs15 ready; tf5 image = /home/leesangjun/images/actquant_tf5_261208.tar (symlink in
  /home1/leesangjun) and actquant:tf5-gs15 on gs15. Slurm E-0045 build 1750588 is now redundant: E-0045 exec_6
  cancels it + dependents and resubmits on the tar (tf5_job.sh still names actquant_tf5_261207.tar / tag tf5-261207: point it at the 261208 tar and its tag);
  check_gpu.py IC=768 -> 1024.
- E-0049 CLOSED win: faithful GGA beats uniform at equal bytes (trace NLL -0.012; worse in the first 256 steps) ->
  C-0146 rival stands. E-0050 decisive prereg (DIR vs GGA vs ACC vs uniform at equal bytes, Qwen3.5-4B, 4 / 6 bits)
  rev 1 (review 1: 3 blocking accepted: accuracy / 6-bit rows + advancement scope, M1/M2 mechanism intervention,
  sanity on E-0049 items, verdict on 300 fresh); rev 2 (review 2: M2 matched budget, accuracy decides advancement,
  mechanism by paired upper bound) LOCKED 00:20. Sanity passed (-0.01161 vs -0.01166), smoke ok; full shards
  E-0050-full-s0..s7 on gs15 (~20-21 GPU-h, budget 24; mechanism edits feasible on ~16% of head-step pairs). E-0047 closed hold (C-0145 parked G-0164).
- pids: process/calls_running.txt. GPUs: Slurm pools + gs15 free GPUs (D-023).
- Hourly check (D-015): last 01:17 (kit 8805e9e current; Slurm drain continues). Next ~02:17.
- /home1 quota 91%: image tars only in /home/leesangjun/images; symlinks in /home1.
- D-034: fix Q-004 (GEMV mask) + Q-006 (Qwen3 YaRN 1.25) in search_tf5 next E-0045 call; search/ only when idle.
- Open decisions: Q-001-3, Q-005, Q-007 model set (none blocks). Records -> GitHub rloop-records hourly (D-035).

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
