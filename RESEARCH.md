# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 07:25 KST

## Now
- Method in use: kit a8cadaa; site gs15-nas (container 163f1ef530de, Cursor session; /SSD/actquant -> /SSD/actquant_rloop/work
  symlink = same checkout). Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh.
- User 12-09 (D-047; §1 main topic): continue here, hourly check + kit pull, keep GPUs busy with gated ideas; **hybrid-model
  W/KV quantization is the main interest** -> T-4 active and first (Q-005 closed). Reply owed: none beyond this turn.
- 23:10 UTC lanes: GPUs 0,1 E-0051 exec_9 (launch_3: J update semantics + NaN paths) + E-0053 exec_1 (Opus; C-0147 feasibility,
  small GPU smoke); 2 E-0044 RUNNING E-0044-full (launch_4 ok, ~2.5 h on 1 GPU; verdict = registered_verdict.json) -> audit; 5 E-0038
  exec_8 (HELMET copy, objective); 6,7 E-0049 bm shards. (d) batch scouts/261208-2306-leV0 (T-1 per-benchmark
  mechanisms, user criterion) running. Gates: prGv -> C-0147 adopted (K1), K3 not (Claude reason wins); 3t3O K3
  (KV handoff) Claude REJECT -> 3t3O adopted 0. E-0038 RUNNING E-0038-full-tf5 (GPU 5, ~2 h; launch_3 issue = pre-lock exposure: distinct picks -> HOLD, calls/pi_launch3_disposition.md) -> finalize, score, audit; E-0051 launch_2 false (NaN
  handling) -> exec_8 Sonnet. E-0054 (Opus, GPUs 3,4): reproduce HybridQuant / GGA / PACE on 2B+4B (engineering).
- T-4: E-0049 byte-matched shards done (rc 0), finalized + scored 23:20: computed verdict KILL (gga4_bm - uni4 NLL
  +0.0070, lower95 +0.0058, n 200) - NOT FINAL (audit_3 running; breakdown pending). leV0 gate: 0 adopted (K1 incremental, K2
  association). E-0051 RUNNING (launch_4 ok) E-0051-full-qwen3 / -llama-a / -llama-b on GPUs 0,1,6 -> finalize -> audit.
  GPU 7 free: blocked until Q-008 (hybrid stack) or a new gated candidate. Scout batch scouts/261208-2204-3t3O (hybrid W / KV / state areas, §1 main topic): litread -> scouts -> gate.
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
