# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-10 11:35

## Now
- GOAL CHANGE (G-31, user 12-11 15:05 KST): W fixed at best quantizer; target = dynamic KV + hybrid KV+state joint; baselines reset. Codex consult RUNNING (scouts/261211-0610-goal-baselines.md) -> reply to user with my view + Codex's, then baseline-table prereg.
- Method: kit 78d8888 (effort medium; executor sonnet default).
  Site container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. PID 1 never reaps: no pid-chained jobs (process/memory.md).
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015; Q-018: at least half of freed lanes go to dense; PI-17 and PI-17r rejected, no dense run yet). Primary eval = long input + long output (user 12-10); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- T-4 menu (user 19:55 / 20:00): W4 only (E-0076: W2 and W3 out), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- E-0091 CLOSED (descriptive, no verdict): hybrid rotated W4+KV4 still -.287 on countdown 8k (cap 69-80% vs 50%); dense knap/grid frozen picks fail.
- E-0096 LOCKED: fp, kv4 DONE (PI: FP 87.5, kv4 77.0, +10.5 [5,16]); kv2p resumed GPU 5 after 6 h timeout at 106/200 (Q-042, cap 30 GPU-h); kv3 resumed GPU 6 (E-0096-L6kv3-r, 159/200). NEXT: finalize call. p2 DONE: HF+PACE48-state 59.0 vs engine+fp32-state 78.5 (+19.5; p3: KV codes identical across paths, so state codec and/or path); rotation on engine -1.5. p3 DONE: path adds nothing; PACE48 state adds +0.018 nats/token (KV4 alone +0.025) -> the p1-vs-p2 19.5-pt gap is the state codec (p4 confirms on accuracy). p5 run E-0096-p5-r1b GPU 4 (5 state codecs x 4 traces, KV fp): on end -> `bash experiments/E-0096/code/p5/finalize5.sh`, then KV4 round per report.md 'Probe p5 / Run status' (lane5q.sh r2, best non-PACE codec). p4 (exec_p4, GPU 2): engine kv4 no-rot WITH PACE48 state -> state codec at fixed path.
- E-0097 LOCKED (C-0163): long_dnll (arm 4) done: unrelated to short_kl at w2/w3 (Spearman ~0) -> picks will differ; arm-6 pre-switch fixed. Running: new200 kv3 GPU 7 (81/200, slow); exec_6 all-KV2 fp-state uniform on 200 then new200 (GPUs 0/1). Q-043: tier frozen from E-0096 kv3 (Ta) and exec_6 kv2 (Tc) vs FP on the 200 -> then picks (arms 2,3,4,6) and runs.
- E-0095 CLOSED: audit HOLD; clip harm only on Qwen3.5-2B (-.083, cap hits), 3.5-4B +.043, dense none; C-0162 refuted (model-specific).
- G-30 (user 12-11, restates G-29 joint KV+state / dynamic KV): PI-18, PI-18r REJECT strong (strawman rival). PI-18r2 = COND vs INDEP component scores in one exact-budget knapsack over KV width x demotion step x state codec, Codex PARK strong (missing: precision for distinct picks -> compute picks first, discordance from paired 32K decodes on held-out calibration items); Claude gate RUNNING (scouts/261211-0440-pi-jointkvstate3).
- Gap scouts (user 00:10 KST): 2 batches + PI-15, 0 adopted; survey knowledge/surveys/2026-12-10-hybrid-kv-dynamic-kv-gaps.md; progressive = dynamic-KV comparator.
- E-0093 engines: dense engine93sw (packed W GEMM, B-inv), sp3 pruning + bit-plane 3-bit; hybrid engine93hq (our AWQ, KV2/3/4 + Hadamard, kv4 476 tok/s B50); engine93pg progressive in acceptance.
- PLAN (12-10 09:25): gap = knapsack/grid objectives miss long-generation failure (unfinished thinking). Order: dense table -> hybrid table -> stage 3 = long-generation-aware score in knapsack vs knapsack/grid on MATH-500 (E-0094).
- FOCUS (Q-019, user 12-10): ONE question — W + KV allocation for LONG REASONING at equal peak memory, dense 8B + hybrid
  4B. Stage 1 benchmarks (E-0087, GPU 3) -> stage 2 one baseline table -> stage 3 method vs knapsack / grid on MATH-500.
  Nothing else new starts before stage 2 ends; running jobs finish.
- Runs (2026-12-10 04:14 UTC; all lanes busy; buffer 0 adopted-untested, 0 locked; dense-search batch gave 0, next dense question from E-0085):
  - E-0090 closed (phase A no-rotation reference: fp 87.0, kv4 65.5, kv3 62.5, kv2 48.5; loss = unfinished).
- Portfolio: last first tests E-0084..E-0093 all on Q-019 / user requests (benchmarks, dense+hybrid stage 2, long-context cells, engine, batch validity).

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0094 CLOSED (audit_2 pass, HOLD): dense 8B MATH-500 think 16K, modeled budget: knap_long - knapsack +5.0 (T1, lb -0.7), +4.0 (T24c, lb 0.0), -0.7 (T24a, saturated); gain = termination; C-0161 held.
- E-0087 stage 1: hybrid MATH 32K FP 87.5 vs KV2 55 (median 11K vs 22K tokens); GPQA/AIME capped on 4B; dense MATH too easy at 32K, AIME 73 vs 60. -> hybrid MATH 32K (E-0090), dense MATH (E-0089).
- E-0085 (dense 8B, MATH think 16K, n=100): fp16 84 = W4+KV4/3/2 (84-85); knapsack@5.155 74, grid@5.155 67 (cap 17/22%). Dense KV2 free; TF baselines' picks fail long reasoning. E-0088 cancelled (Q-021).
- E-0086: on 4B long thinking, asymmetric clipping costs .10 (cap .26 vs .16); AWQ-only = GPTQ = BF16 -> Q-020 stage-2 recipe AWQ-only.
