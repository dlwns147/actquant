# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-10 11:35

## Now
- Method: kit 78d8888 (effort medium; executor sonnet default).
  Site container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. PID 1 never reaps: no pid-chained jobs (process/memory.md).
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015; Q-018: at least half of freed lanes go to dense; PI-17 and PI-17r rejected, no dense run yet). Primary eval = long input + long output (user 12-10); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- T-4 menu (user 19:55 / 20:00): W4 only (E-0076: W2 and W3 out), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- E-0091 rev 6 LOCKED: dense uniform rest ended (r8-g5 ok; r7-g4 exit 1 after fp16 done) -> rows built (B countdown 8k: fp16 .472, W4KV4 .333, W4KV2 .056; KV2 = loops / unfinished); knap/grid lanes done -> exec_9 (pid 643315) builds rows; hybrid FP done (A .418, B .525); hybrid W4 all done -> exec_12 rows + finalize (cell A partial: kv2p .244, kv3 .379, kv4 .384 vs FP .418); rows script code/hybrid_q_rows.py when ends; hybrid waits engine93hp PASS.
- E-0096 (rotated hybrid stage-2 table, MATH 32K, engine93hq): review_1 + exec_1 (GPUs 5/7) in parallel.
- E-0095 CLOSED: audit HOLD; clip harm only on Qwen3.5-2B (-.083, cap hits), 3.5-4B +.043, dense none; C-0162 refuted (model-specific).
- Gap scouts (user 00:10 KST): 2 batches + PI-15, 0 adopted; survey knowledge/surveys/2026-12-10-hybrid-kv-dynamic-kv-gaps.md; progressive = dynamic-KV comparator.
- E-0093 engines: dense engine93sw (packed W GEMM, B-inv), sp3 pruning + bit-plane 3-bit; hybrid engine93hq (our AWQ, KV2/3/4 + Hadamard, kv4 476 tok/s B50); engine93pg progressive in acceptance.
- PLAN (12-10 09:25): gap = knapsack/grid objectives miss long-generation failure (unfinished thinking). Order: dense table -> hybrid table -> stage 3 = long-generation-aware score in knapsack vs knapsack/grid on MATH-500 (E-0094).
- FOCUS (Q-019, user 12-10): ONE question — W + KV allocation for LONG REASONING at equal peak memory, dense 8B + hybrid
  4B. Stage 1 benchmarks (E-0087, GPU 3) -> stage 2 one baseline table -> stage 3 method vs knapsack / grid on MATH-500.
  Nothing else new starts before stage 2 ends; running jobs finish.
- Runs (2026-12-10 04:14 UTC; all lanes busy; buffer 0 adopted-untested, 0 locked; dense-search batch gave 0, next dense question from E-0085):
  - E-0090 closed (phase A no-rotation reference: fp 87.0, kv4 65.5, kv3 62.5, kv2 48.5; loss = unfinished).
  - E-0094 (stage 3): picks done (15, +-1%), gate branch (iii); MATH-500 11 arms T24a+T1 n300 RUNNING GPUs 0-4 (engine93sw), ends ~02:00-03:00 UTC; arm 6 progressive waits engine93pg acceptance (GPU 6), charge measured peak. NEXT on lane ends: tables call. Deviations Q-034..Q-038.
- Portfolio: last first tests E-0084..E-0093 all on Q-019 / user requests (benchmarks, dense+hybrid stage 2, long-context cells, engine, batch validity).

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0087 stage 1: hybrid MATH 32K FP 87.5 vs KV2 55 (median 11K vs 22K tokens); GPQA/AIME capped on 4B; dense MATH too easy at 32K, AIME 73 vs 60. -> hybrid MATH 32K (E-0090), dense MATH (E-0089).
- E-0085 (dense 8B, MATH think 16K, n=100): fp16 84 = W4+KV4/3/2 (84-85); knapsack@5.155 74, grid@5.155 67 (cap 17/22%). Dense KV2 free; TF baselines' picks fail long reasoning. E-0088 cancelled (Q-021).
- E-0086: on 4B long thinking, asymmetric clipping costs .10 (cap .26 vs .16); AWQ-only = GPTQ = BF16 -> Q-020 stage-2 recipe AWQ-only.
