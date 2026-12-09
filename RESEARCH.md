# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 07:25 KST

## Now
- Method in use: kit a8cadaa; site gs15-nas (container 163f1ef530de, Cursor session; /SSD/actquant -> /SSD/actquant_rloop/work
  symlink = same checkout). Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh.
- User 12-09: CHARTER §1 main topic = hybrid W/KV (T-4 first); Transformer = a score reflecting what drives each benchmark
  (T-1, benchmark-free dropped); hybrid baselines = related work (not knapsack / grid); dev model Qwen3.5-2B in
  /SSD/huggingface (D-051); replies in Korean (D-050); GPU / result checks <= 30 min (D-049). Reply owed: Q-008 answer.
- Runs (23:25 UTC): GPU 0,1,6 E-0051 full (3 shards) -> finalize.sh (acceptance.json) -> audit. GPU 2 free (E-0044 closed). GPU 5 free (E-0038 closed). GPU 3,4 E-0054 RUNNING 11 jobs (~3.5 h; then finalize.sh + score.py, breakdown) (Opus:
  reproduce HybridQuant / GGA / PACE on 2B + 4B, engineering). E-0053 done (feasibility holds for pooled
  knapsack-vs-s0le at 5.762) -> E-0055 RUNNING full scoring (3 jobs GPU 7, ETA ~08:00 UTC; s0le job waits for fp16 by design, its idle log is not a stall; launched by exec_1 without the pre-launch check -> launch_1 after the fact) -> finalize.sh -> audit.
- GPU 7 = E-0055; further hybrid work blocked until Q-008 (hybrid stack + baselines, proposal.md in scouts/261208-2245-hybrid-components) is
  answered, or a new gated candidate. Batches today: prGv 1 adopted (C-0147), 3t3O 0, leV0 0.
- Next new input for a batch: E-0049 closed (pivot bytes, no-pivot GGA wins) -> hybrid allocation batch once Q-008 fixes
  the stack. Kit issues to send when issue.py works: process/kit_issues_pending.md.
- E-0056 closed (HOLD, audit pass). GPU 2/5 free: PI candidate pi-Tw6v not adopted (Claude: must beat the output-level copy margin). E-0058 LAUNCHED 03:43 GPU 3 (launch_1 ok; 32K then 8K; only 8K spend-testable). Batches: 3Ra8 0, Gw3u 1, g9yk 0; Je6r 0. GPU 1/6: E-0057 (feasibility, C-0145 revival via ingestion state writeback, Qwen3.5-2B) LAUNCHED 03:25 (launch_3 ok, hash 9f3782ac): 8K GPU 1 (~1.3 h), 32K GPU 6 (~4.1 h) -> finalize.sh -> registered_verdict.json -> audit. 03:05 hourly: kit a8cadaa current; /SSD 96% (162 GB); E-0054 all jobs done except trace-4b (GPU 4) -> then finalize + score.py + breakdown; GPU 3: batch 0y0e adopted C-0149 (T-4: hybrid wrong records from GDN key producers vs stored K) -> E-0058 feasibility (GPU 3) LOCKED 03:26 -> exec_1 ready (hash 8ae1cb3f; 26 s per prompt pair; only 8K testable, 32K saturated) -> launch_1 running. Armed wait: watch.py --until 03:35. Open: Q-001-3, Q-007, Q-008.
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

## Recent
- 12-09 · E-0056 HOLD (audit pass): 16 retrieval heads localize copy recovery (0.49 vs random 0.22) but weights tie cache (0.485 vs 0.471); C-0148 refuted.
- 12-09 · E-0044 KILL (audit_2 pass): targeted key-subspace restores recover <=26% of copy divergences; W_q/W_k restore > key-cache restore; C-0144 refuted.
- 12-09 · E-0038 KILL (audit pass): dependency-guided and matched search lock the same config (dep6), 0 pp; C-0134 refuted.
- 12-09 · E-0053 done (feasibility C-0147): pooled knapsack-vs-s0le +35 net at 5.762; no class pile-up beyond FP16's own.
- 12-09 · E-0049 KILL (audit pass): at equal stored bytes pivoted GGA loses to uniform (+0.0070 NLL); no-pivot GGA wins (-0.0086).
- 12-09 · CHARTER §1 main topic: hybrid W/KV (user); T-4 active. Kit -> 37609d5. E-0052 abandoned.
- 12-09 · E-0050 KILL (audit pass): DIR allocation loses to GGA at equal bytes (4-bit acc -14 pp [-18,-10]); C-0146 refuted (G-0165).
- 12-09 · E-0049 win (feasibility): faithful GGA > uniform at equal bytes; C-0146 rival established.
- 12-08/09 · E-0048 done, audit pass but locked parity criteria not met (48/48); packed allowed only where E-0051 shows metric-level equivalence.
- 12-08 · E-0047 hold (feasibility): C-0145 parked, C-0146 needs a faithful GGA (E-0049).
- 12-08 · E-0046 done: gs15 lanes + tf5 image tar (engineering).
- 12-07 · E-0035 HOLD, audit fail (strict scorer 0/2048 = floor; parsed: rank corr 0.862, pick gain +0.78 pp [-4.98, +6.63]); C-0122 stays hypothesized.
- 12-07/08 · gates: idea board 0/21; batches 1-4: 0/2, 1/2 (C-0144), 2/2 (C-0145, C-0146), 0/2.
- 12-07 · kit move from the rloop engine (process/CHANGELOG.md).
