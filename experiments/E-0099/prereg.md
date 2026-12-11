# E-0099 — benchmark suite beyond MATH: long-input and long-output tasks that separate KV settings at fixed W4, dense Qwen3-8B and hybrid Qwen3.5-4B (measurement)

kind: measurement (task screen; no method claim). User 12-11: "벤치마크도 수학만 보는게 아니라 다양하게 보자고 했었는데? dense 의 경우 긴 입력 / 긴 출력 나눠서 봐야 하고" (G-21, G-26, G-27).

- Id: E-0099
- Gap: every G-31 verdict so far (E-0089 / E-0094 dense, E-0090 / E-0097 / E-0098 hybrid) is MATH thinking: short input,
  long output. The long-input regime (CHARTER 1.2: >= 16K input, G-25) has only E-0091's descriptive cells (n 16-80),
  and no task other than MATH has been shown to separate W4+KV4 / KV3 / KV2 with a resolvable paired gap. A method
  contest judged on MATH alone cannot claim "long-generation benchmarks" (CHARTER 1.1, 7).
- Parent: E-0087 (stage-1 task choice: MATH kept; GPQA / AIME capped on 4B), E-0091 (html_to_tsv 2k and countdown 8k
  cells, dense + hybrid, descriptive), E-0091 p3 (task lengths, results/probes/p3_tasks.md). This run widens E-0087's
  screen to the G-27 list and gives each task the noise numbers a verdict needs.
- Premises: E-0091 dense (engine93sp3 packed, fp16 / W4KV4 / W4KV2): html_to_tsv 2k n 16 .417 / .401 / .167;
  countdown 8k n 72 .472 / .333 / .056 (cap .444 / .625 / .792). Hybrid FP html_to_tsv 2k n 20 .418, countdown 8k n 80
  .525 (cap 50%). E-0087 / E-0090: hybrid MATH 32K FP 87.5, KV2 55.0. E-0093: dense engine93sw / hybrid engine93hq
  packed paths batch-invariant bitwise at B 1/8/24 (exec_5 of E-0098 found a B 2 vs B 192 token split for the hybrid
  engine: here every arm of one task runs at the same B and composition). None audited (measurements).
- Strongest comparator: none (task screen). The arms are the uniform settings every later method must beat or explain.
- Published reference numbers: per task, the benchmark's published FP number for the nearest model (Qwen3-8B /
  Qwen3.5-4B thinking where reported; LongProc paper Table 2 for its tasks; LongBench v2 leaderboard; LiveCodeBench
  v6 board); our FP row is compared to it with the setting difference written out. Not a reproduction criterion.
- Gate lines: none (user-requested measurement).
- Estimand: per (model, task): FP accuracy and cap rate; the paired gaps FP - W4KV4, W4KV4 - W4KV3, W4KV3 - W4KV2,
  W4KV4 - W4KV2 with paired bootstrap 95% CI, and the discordance rate of each pair; GPU-s per item.
- Hypothesis: long-output tasks with exact rule scorers (countdown, path_traversal, tom_tracking, travel_planning)
  separate KV2 from KV4 as MATH does (E-0091 countdown: -.277 dense); long-input tasks separate them less at KV4 / KV3
  and only through copy-fidelity failures (html_to_tsv: wrong cells copied).
- Rival mechanism: the KV2 loss on long-output tasks is termination / looping (cap rate) rather than wrong content; then
  accuracy-given-finish is flat across arms while cap rate carries the whole gap. Read by the finished / capped split.
- Code change: new (task loaders and rule scorers for the tasks not yet in the repo; engine glue).
- Inputs: LongProc data + scorers (github princeton-pli/LongProc; html_to_tsv 2k, path_traversal 2k, tom_tracking 8k,
  countdown 8k, travel_planning 8k), LongBench v2 (THUDM/LongBench-v2, CoT setting), LooGLE longdep_qa (bigai-nlco/LooGLE),
  LiveCodeBench v6 (175 problems, local test runner), ZebraLogic grid mode (sizes 5x5-6x6), AIME 2025; E-0091
  probe files; dense engine93sw (E-0093 code) with the AWQ table W4 (G-13, Q-020 recipe); hybrid engine93hq (E-0093)
  with W4 awqclipstd (E-0095). The executor downloads missing data once (utils/fetch_offline_data.py pattern) and
  records sha256 of every data file.
- Tasks and cells (input / output):
  - Long input (>= 16K in, some output): LI1 LongProc html_to_tsv 2k (items with input >= 16K, gold ~1.6K out);
    LI2 LongBench v2 CoT, items 16K-64K after the chat template (MC letter after <= 2K reasoning; Qwen3-8B context
    32K, items over 32K - 3K are dropped for dense and recorded); LI3 LooGLE longdep_qa MC, items >= 16K.
  - Long output (short input, output spread): LO1 path_traversal 2k (~1.4K), LO2 travel_planning 8k (~5.2K),
    LO3 countdown 8k (~7.7K), LO4 tom_tracking 8k (~8.2K), LO5 LiveCodeBench v6 (thinking), LO6 ZebraLogic 5x5-6x6
    (thinking), LO7 AIME 2025 (thinking, 30 items: report only, too few for a gap).
  - Thinking mode for LI2, LO5-LO7 (cap 32,768 dense / 32,768 hybrid); LongProc tasks with the benchmark's own
    generation length (3072 / 9216) and non-thinking, as LongProc specifies. Items are fixed by seed 99099, disjoint
    from every item E-0087..E-0098 used.
- Units: one item (one sampled generation per item with a per-item seed shared by all arms).
- Units per arm: 100 per (model, task) cell (fewer where the task has fewer eligible items: LO7 30, LI1 dense = all
  eligible >= 16K items up to 100).
- Pairing: paired.
- Arms (per model; W4 fixed as G-31): A_fp = BF16 weights + BF16 KV (+ fp32 state, hybrid); B4 = W4 + KIVI-4;
  B3 = W4 + KIVI-3; B2 = W4 + KIVI-2 (all packed, Hadamard as E-0096; hybrid state fp32); B42 = W4 + progressive
  KIVI 4->2 (E-0078 / engine93pg schedule). Hybrid runs use the reference GDN path unless exec_6 of E-0098 shows
  flash-linear-attention matches it (then fla for every hybrid arm of this experiment, never mixed).
- Scorer: each task's official rule scorer (LongProc evaluate per task; LongBench v2 letter match; LooGLE option
  match; LiveCodeBench pass@1 on its tests in a sandboxed CPU job; ZebraLogic cell-exact puzzle accuracy; AIME integer
  match). Capped generations score 0.
- Breakdown: task, input-length bin (16-24K / 24-32K / > 32K for LI), output-length bin, finished vs capped,
  difficulty / level field where the task has one, failure type (loop, format, wrong copy, wrong answer).
- Recorded: per unit generated text, token counts, first-cap position, per-token top-1 / top-2 margin, entropy and
  chosen-token log-prob (as E-0096), measured peak memory per job, GPU-s per item.
- Sanity test: (1) each scorer on the benchmark's own gold outputs scores 1.0 (or its documented ceiling) on 20 items;
  (2) dense A_fp on 8 items reproduces E-0091's html_to_tsv / countdown FP tokens bitwise where the item overlaps (else
  the B1 vs B8 identity check on 8 items); (3) the packed B4 / B2 stored K/V equals fake quant (E-0093 acceptance) on
  2 items per task.
- Sample size: at n = 100 a paired tie with discordance d has 95% half-width 1.96 sqrt(d / 100): d = 0.20 -> 8.8 pts,
  d = 0.10 -> 6.2 pts. The screen only has to find tasks whose FP - B2 gap is resolvable (E-0091 dense countdown -.277
  at n 72; hybrid MATH +32.5) and to measure d for each pair, which sizes later verdict cells.
- Test: paired bootstrap 95% CI (10k) per pair and cell; no Holm (descriptive), every interval reported.
- Selection rule (registered, applied after all cells end; this is what the screen decides): a task is KEPT for the
  G-31 method contests of a model when (a) A_fp cap rate <= 30%, (b) the FP - B2 gap has a 95% lower bound > 0, and
  (c) the B4 - B2 discordance >= 10%. Per model the suite = all kept long-input tasks + all kept long-output tasks,
  with at least one of each; if a regime keeps none, its task with the largest FP - B2 lower bound is kept and
  labelled weak. The suite and each kept task's measured d go into process/frontier.md and the next preregs.
- Threshold basis: 30% cap = E-0087's GPQA / AIME exclusion level; 10% discordance = the level at which n = 400 resolves
  a 5-pt difference (E-0098 sample-size note).
- Budget: <= 64 GPU-h (experiment cap): dense ~35 GPU-h (10 cells x 5 arms x 100 items), hybrid ~25 GPU-h; executor
  $ cap 40. Shards by item block; all arms of one (model, task, block) in ONE job so they share GPU type and batch.
- Where: dense on Slurm A100-80GB / H200 / H200-ZT / B200-ZT / RTXPro6000 (D-064; one GPU type per (task, block)
  job; recorded); hybrid on gs15 free GPUs, then Slurm RTXPro6000 (E-0098 exec_5: H200 does not reproduce hybrid).
- Actions: the selection rule's output is the benchmark suite of every later G-31 contest (dense and hybrid); a model
  where no long-input task is kept gets a long-input redesign question (longer inputs, RULER-class tasks) to the user.
