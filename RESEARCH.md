# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-10 11:35

## Now
- Method: kit d64872c (frontier-first; PARK names its missing fact;
  launch recheck after any fix). Site gs15-nas container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. PID 1 never reaps: no pid-chained jobs (process/memory.md).
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015; Q-018: at least half of freed lanes go to dense; PI-17 and PI-17r rejected, no dense run yet). Primary eval = long input + long output (user 12-10); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- T-4 menu (user 19:55 / 20:00): W4 only (E-0076: W2 and W3 out), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- E-0091 rev 6 LOCKED: dense uniform rest ended (r8-g5 ok; r7-g4 exit 1 after fp16 done) -> rows built (B countdown 8k: fp16 .472, W4KV4 .333, W4KV2 .056; KV2 = loops / unfinished); knap/grid lanes done -> exec_9 (pid 643315) builds rows; hybrid FP arm done (A .418, B .525); hybrid waits engine93hp PASS.
- E-0095: full-A GPU 1 (3.5-4B) / full-B GPU 3 (3.5-2B); par-C GPU 0 (3-1.7B both arms), par-D GPU 7 (3-4B clip; B keeps 3-4B awqonly); guard SIGSTOPs A/B shells and kills them after their last cell (rc 137 expected); finalize.sh must add par-C/D. NEXT when all end: finalize.sh + tables; 2B floor risk.
- Gap scouts (user 00:10 KST: hybrid KV+state, dynamic KV): 2 batches + PI-15 (dither), 0 adopted (dispositions.md in both batches); progressive KV4->KV2 = dynamic-KV comparator. E-0093 p4: engine93hp bitwise B-inv, 19 GiB vs 76 fake at B50; lacks KV3/PACE packed + awqclipstd W4 -> step 13 engine93hq built (awqclipstd codes, KV3 bit planes, kv2p graph fix; PACE state still fake), CPU checks pass; KV3 kernel bug fixed (exec_12); acceptance lanes s13lane6 GPU 5 + s13lane6b (kv4, waits GPU 6); watch kv2p packed-vs-fake gap 0.3-0.9 -> then E-0091 hybrid W4 arms.
- E-0093 engines: dense engine93s (566 tok/s B24 16K, bitwise B-inv). Step 11 engine93sp2 (Q-031): exact vs fake, B-inv, KV +4% over formula (3-bit packing), refuses prompts <=128 -> Q-032: layout bytes priced; mask at first K-group; engine93sp3 built: bytes/formula 1.006, bit-plane 3-bit (D-061); acceptance PASS (packed == fake, B-inv, bytes = kvlayout); step 14 W4 GEMM exec_13 (pid 646680, GPU 4); s11lane2 GPU 6 ends ~16:20 UTC. Hybrid engine93hp 4B accept in s8 lanes; s7lane3 GPU 1. Next: W4 GEMM.
- PLAN (told the user 12-10 09:25): gap = knapsack/grid objectives miss long-generation failure (unfinished thinking): dense picks -10/-17 at 5.155 GiB while W4+KV2 = fp16; hybrid KV2 / clipping fail only when long. Order: E-0089 dense table -> E-0087 benchmarks -> hybrid table -> stage 3 = long-generation-aware score (whole-trace dNLL, E-0073 rho .77-.93) inside knapsack vs knapsack / grid on MATH-500. Not doing: scouts, side checks, review loops on minor checks. Write the stage-3 prereg while E-0089 runs.
- FOCUS (Q-019, user 12-10): ONE question — W + KV allocation for LONG REASONING at equal peak memory, dense 8B + hybrid
  4B. Stage 1 benchmarks (E-0087, GPU 3) -> stage 2 one baseline table -> stage 3 method vs knapsack / grid on MATH-500.
  Nothing else new starts before stage 2 ends; running jobs finish.
- Runs (2026-12-10 04:14 UTC; all lanes busy; buffer 0 adopted-untested, 0 locked; dense-search batch gave 0, next dense question from E-0085):
  - E-0090 hybrid stage-2: phase A (fp/kv4/kv3/kv2 x200, GPUs 0,3,7, ends ~01:30-02:30 KST) = no-rotation reference; phase B STOPPED (Q-028, D-058 KIVI+Hadamard). Rotated hybrid table re-runs on engine93hp after E-0093 step 8 (exec_5, pid 553949).
  - E-0089 DONE (dense, 200 MATH, 16K): fp16 93.0; W4KV4 91.0, KV3 90.0, KV2 89.5; @5.155 GiB knap 82.5 / grid 78.5 (loss = unfinished thinking; Q-025r stands). E-0094 LOCKED; calib done; check redesign Q-034 -> 47/48 within 0.001 (one +0.00101) -> Q-035 proceed + ranking guard -> exec_4 (pid 657661): check 8 traces, scorer GPUs 0/2, re-price arms 2/3 under sp3 (GPU 6), tiers, picks, budget gate at measured 250-290 tok/s.
- Portfolio: last first tests E-0084..E-0093 all on Q-019 / user requests (benchmarks, dense+hybrid stage 2, long-context cells, engine, batch validity).

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0087 stage 1: hybrid MATH 32K FP 87.5 vs KV2 55 (median 11K vs 22K tokens); GPQA/AIME capped on 4B; dense MATH too easy at 32K, AIME 73 vs 60. -> hybrid MATH 32K (E-0090), dense MATH (E-0089).
- E-0085 (dense 8B, MATH think 16K, n=100): fp16 84 = W4+KV4/3/2 (84-85); knapsack@5.155 74, grid@5.155 67 (cap 17/22%). Dense KV2 free; TF baselines' picks fail long reasoning. E-0088 cancelled (Q-021).
- E-0086: on 4B long thinking, asymmetric clipping costs .10 (cap .26 vs .16); AWQ-only = GPTQ = BF16 -> Q-020 stage-2 recipe AWQ-only.
