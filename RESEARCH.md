# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 20:20

## Now
- Method: kit d64872c (frontier-first: process/frontier.md before any scout batch — reader running, scripts copied; dry batch is not a stop; next batch prepared while a gate runs; PARK names its missing fact;
  launch recheck after any fix). Site gs15-nas container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. PID 1 never reaps: no pid-chained jobs (process/memory.md).
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015; Q-018: at least half of freed lanes go to dense; PI-17 and PI-17r rejected, no dense run yet). Primary eval = long input + long output (user 12-10); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- E-0068 comparator (4B): W4+KV4+any state codec ~fp; KV2 -.14 think; W3 collapses (saves only 0.4 of 24 GiB at 128Kx16, KV2 saves 8) -> lever = per-layer KV bits.
- T-4 menu (user 19:55 / 20:00): W4 only (E-0076: W2 and W3 out), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- Long-context (user 12-10): E-0091 LOCKED rev 5 = two cells (html_to_tsv 16-24K/2K; countdown ~6.5K/8K), dense 5 arms + hybrid 3; exec_2 waits for GPUs 5,6 (E-0089 end ~11:30), timing pilot then n.
- E-0093 (user): batch>1 changes values? step A code reading (padding in KIVI groups / state) running; if a bug, E-0085/89/90 fix + rerun. D-054: make our engine batch-invariant -> E-0093 exec_2 (brief written) starts when exec_1 (step A) ends.
- D-055 (user): dense ALWAYS uses the KIVI packed kernel from now on -> E-0093 next round builds the batched packed dense engine (varlen, per-layer bits, batch-invariant).
- D-053 (user): keep real generation; make it fast -> E-0092 vLLM fake-quant KV path (venv, review_1 + exec_1 build).
- PLAN (told the user 12-10 09:25): gap = knapsack/grid objectives miss long-generation failure (unfinished thinking): dense picks -10/-17 at 5.155 GiB while W4+KV2 = fp16; hybrid KV2 / clipping fail only when long. Order: E-0089 dense table -> E-0087 benchmarks -> hybrid table -> stage 3 = long-generation-aware score (whole-trace dNLL, E-0073 rho .77-.93) inside knapsack vs knapsack / grid on MATH-500. Not doing: scouts, side checks, review loops on minor checks. Write the stage-3 prereg while E-0089 runs.
- FOCUS (Q-019, user 12-10): ONE question — W + KV allocation for LONG REASONING at equal peak memory, dense 8B + hybrid
  4B. Stage 1 benchmarks (E-0087, GPU 3) -> stage 2 one baseline table -> stage 3 method vs knapsack / grid on MATH-500.
  Nothing else new starts before stage 2 ends; running jobs finish.
- Runs (2026-12-10 04:14 UTC; all lanes busy; buffer 0 adopted-untested, 0 locked; dense-search batch gave 0, next dense question from E-0085):
  - E-0090 = stage-2 HYBRID table (MATH 200, 32K; uniform KV4/3/2 + layer-wise / mixed / progressive / knapsack at tiers KV3 and KV2.5). LOCKED. Phase A (fp/kv4/kv3/kv2 x 200) on GPUs 0,3,7 since 09:37, ends ~16:30-17:30 (~18 GPU-h). Phase B: 8 picks, n=150 (cost rule), exec_2 launches them on GPUs 1,2,4,5,6 after E-0089 ends (~11:30).
  - E-0089 phase A: fp16 93.0, W4+KV2 89.5 (-3.5 [-7,-0.5]); phase B (W4+KV4/3, knap_lo, grid_lo) on GPUs 1,2,4,5,6 to ~11:30 -> finalize. Q-022: P1-P4 not built; next dense table at batch 24. 09:15: E-0089 = stage-2 DENSE table (MATH 200 think 16K, budgets B_hi/B_mid/B_lo, uniform/knapsack/grid/KVTuner-style/weight-first). LOCKED 09:17 (review_3 pass). exec_1: phase A (fp16, W4+KV2) running on GPUs 1,2,4,5 since 09:17; phase B (tier enumeration, picks) launches on 6,7 then freed lanes. E-0083 full-c FAILED (waits, Q-019). E-0085 audit before stage-3 citation.
- Portfolio: last first tests E-0084..E-0093 all on Q-019 / user requests (benchmarks, dense+hybrid stage 2, long-context cells, engine, batch validity).
- Open claims under test: none. Parked today: C-0152, C-0153 (Q-016), C-0155, C-0156, C-0157, C-0158.
- Kit issues to send: process/kit_issues_pending.md.

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0087 stage 1: hybrid MATH 32K FP 87.5 vs KV2 55 (median 11K vs 22K tokens); GPQA/AIME capped on 4B; dense MATH too easy at 32K, AIME 73 vs 60. -> hybrid MATH 32K (E-0090), dense MATH (E-0089).
- E-0085 (dense 8B, MATH think 16K, n=100): fp16 84 = W4+KV4/3/2 (84-85); knapsack@5.155 74, grid@5.155 67 (cap 17/22%). Dense KV2 free; TF baselines' picks fail long reasoning. E-0088 cancelled (Q-021).
- E-0084 (4B dev, think 16K): KV4 .803, KV3 .840, KV2.5 mix .763, KV2 .690 -> KV3 is a free step; stage 2 must include KV3.
- E-0086: on 4B long thinking, asymmetric clipping costs .10 (cap .26 vs .16); AWQ-only = GPTQ = BF16 -> Q-020 stage-2 recipe AWQ-only.
# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 20:20

## Now
- Method: kit d64872c (frontier-first: process/frontier.md before any scout batch — reader running, scripts copied; dry batch is not a stop; next batch prepared while a gate runs; PARK names its missing fact;
  launch recheck after any fix). Site gs15-nas container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. PID 1 never reaps: no pid-chained jobs (process/memory.md).
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015; Q-018: at least half of freed lanes go to dense; PI-17 and PI-17r rejected, no dense run yet). Primary eval = long input + long output (user 12-10); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- E-0068 comparator (4B): W4+KV4+any state codec ~fp; KV2 -.14 think; W3 collapses (saves only 0.4 of 24 GiB at 128Kx16, KV2 saves 8) -> lever = per-layer KV bits.
- T-4 menu (user 19:55 / 20:00): W4 only (E-0076: W2 and W3 out), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- Long-context (user 12-10): E-0091 LOCKED rev 5 = two cells (html_to_tsv 16-24K/2K; countdown ~6.5K/8K), dense 5 arms + hybrid 3; exec_2 waits for GPUs 5,6 (E-0089 end ~11:30), timing pilot then n.
- E-0093 (user): batch>1 changes values? step A code reading (padding in KIVI groups / state) running; if a bug, E-0085/89/90 fix + rerun. D-054: make our engine batch-invariant -> E-0093 exec_2 (brief written) starts when exec_1 (step A) ends.
- D-055 (user): dense ALWAYS uses the KIVI packed kernel from now on -> E-0093 next round builds the batched packed dense engine (varlen, per-layer bits, batch-invariant).
- D-053 (user): keep real generation; make it fast -> E-0092 vLLM fake-quant KV path (venv, review_1 + exec_1 build).
- PLAN (told the user 12-10 09:25): gap = knapsack/grid objectives miss long-generation failure (unfinished thinking): dense picks -10/-17 at 5.155 GiB while W4+KV2 = fp16; hybrid KV2 / clipping fail only when long. Order: E-0089 dense table -> E-0087 benchmarks -> hybrid table -> stage 3 = long-generation-aware score (whole-trace dNLL, E-0073 rho .77-.93) inside knapsack vs knapsack / grid on MATH-500. Not doing: scouts, side checks, review loops on minor checks. Write the stage-3 prereg while E-0089 runs.
- FOCUS (Q-019, user 12-10): ONE question — W + KV allocation for LONG REASONING at equal peak memory, dense 8B + hybrid
  4B. Stage 1 benchmarks (E-0087, GPU 3) -> stage 2 one baseline table -> stage 3 method vs knapsack / grid on MATH-500.
  Nothing else new starts before stage 2 ends; running jobs finish.
- Runs (2026-12-10 04:14 UTC; all lanes busy; buffer 0 adopted-untested, 0 locked; dense-search batch gave 0, next dense question from E-0085):
  - E-0090 = stage-2 HYBRID table (MATH 200, 32K; uniform KV4/3/2 + layer-wise / mixed / progressive / knapsack at tiers KV3 and KV2.5). LOCKED. Phase A (fp/kv4/kv3/kv2 x 200) on GPUs 0,3,7 since 09:37, ends ~16:30-17:30 (~18 GPU-h). Phase B: 8 picks, n=150 (cost rule), exec_2 launches them on GPUs 1,2,4,5,6 after E-0089 ends (~11:30).
  - E-0089 phase A: fp16 93.0, W4+KV2 89.5 (-3.5 [-7,-0.5]); phase B (W4+KV4/3, knap_lo, grid_lo) on GPUs 1,2,4,5,6 to ~11:30 -> finalize. Q-022: P1-P4 not built; next dense table at batch 24. 09:15: E-0089 = stage-2 DENSE table (MATH 200 think 16K, budgets B_hi/B_mid/B_lo, uniform/knapsack/grid/KVTuner-style/weight-first). LOCKED 09:17 (review_3 pass). exec_1: phase A (fp16, W4+KV2) running on GPUs 1,2,4,5 since 09:17; phase B (tier enumeration, picks) launches on 6,7 then freed lanes. E-0083 full-c FAILED (waits, Q-019). E-0085 audit before stage-3 citation.
- Portfolio: last first tests E-0084..E-0093 all on Q-019 / user requests (benchmarks, dense+hybrid stage 2, long-context cells, engine, batch validity).
- Open claims under test: none. Parked today: C-0152, C-0153 (Q-016), C-0155, C-0156, C-0157, C-0158.
- Kit issues to send: process/kit_issues_pending.md.

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0087 stage 1: hybrid MATH 32K FP 87.5 vs KV2 55 (median 11K vs 22K tokens); GPQA/AIME capped on 4B; dense MATH too easy at 32K, AIME 73 vs 60. -> hybrid MATH 32K (E-0090), dense MATH (E-0089).
- E-0085 (dense 8B, MATH think 16K, n=100): fp16 84 = W4+KV4/3/2 (84-85); knapsack@5.155 74, grid@5.155 67 (cap 17/22%). Dense KV2 free; TF baselines' picks fail long reasoning. E-0088 cancelled (Q-021).
- E-0084 (4B dev, think 16K): KV4 .803, KV3 .840, KV2.5 mix .763, KV2 .690 -> KV3 is a free step; stage 2 must include KV3.
- E-0086: on 4B long thinking, asymmetric clipping costs .10 (cap .26 vs .16); AWQ-only = GPTQ = BF16 -> Q-020 stage-2 recipe AWQ-only.
- E-0080: measured packed peak; KV saving real only with chunked prefill; progressive = KV2 at long input. E-0079: C-0160 dropped; KV3 costs 1/8 of KV2 on fixed text.
