# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-10 11:35

## Now
- Lanes 12-11 22:5x: gs15 8/8 (E-0097 arms 2/3/4/6 new200; E-0098 S1-S4; S3 ~32 min x 18 batches, S4 ~20 min x 36: ~10-12 h, GDN on the torch path). Slurm 80 GB+ idle: no gated work there until E-0099 locks (exec_1 probes); RTXPro6000 2/4 (exec_6 jobs), exec_7 packed rows.
- E-0099 (D-066) review_1 ok_to_lock false (7 blocking: KEEP rule must use B4-B2 gap, no forced fallback, partial-credit scores, LooGLE format, length/budget feasibility, cap decomposition, cost); user task choice 12-11 (long out: MATH, LCB v6, ZebraLogic, countdown 8k, travel 8k, path 2k; long in: LongBench v2 CoT + RULER-hard 32K only, D-068); exec_1 probes (manifest, scorers, throughput) running, then prereg rewrite + review_2. Was: suite screen beyond MATH, dense + hybrid, long input (html_to_tsv 2k, LongBench v2 CoT, LooGLE) vs long output (LongProc path/travel/countdown/tom, LiveCodeBench v6, ZebraLogic, AIME25), arms FP/KV4/KV3/KV2/prog at W4, n 100; dense on Slurm 80GB+.
- PI ON CLUSTER since 12-11 21:3x KST (gsai-login-2; D-064 compute order gs15 > A100-80GB/H200/H200-ZT/B200/RTXPro6000 > 48 GB). E-0098 exec_5 DONE (Slurm port: RTXPro6000 bitwise = gs15, H200 not; assets copied; tokens depend on batch size, B2 vs B192). S1 (all A picks) GPU 7, S2-S4 GPUs 2/4/5 on gs15. exec_6 running: generation arms A3/A6/S (none exists), B1 vs B16 check, fla probe. C leader on A rows: A3 (quality-only). Earlier: PI STOPPED on gs15 (D-063, 12-11 21:10 KST); moving to cluster (D-062): next PI starts from process/handover_gs15_to_cluster.md. gs15 jobs keep going (E-0097 arms 2/3/4/6, E-0098-freeze GPU 5, E-0098-s1-part2 GPU 7); no call running. Next: when freeze ends, rerun S1 command (adds A3/A5), then S2-S4, stage 4 freeze, 400-item rows; E-0097 scoring when all arms x 400 end.
- GOAL CHANGE (G-31, user 12-11 15:05 KST): W fixed at best quantizer; target = dynamic KV + hybrid KV+state joint; baselines reset. Codex advice: scouts/261211-0610-goal-baselines.md. E-0098 LOCKED (C-0164) after review_4; exec_2 DONE (ports; A3/A5/A6 quality-only; HybridQuant recipe and KV4 infeasible at Tc); exec_3 DONE (state-row scorer; Q-047 30 GPU-h); NEXT FREE GPU -> A6 smoke (report '## exec_4' Needs GPU, 0.1 GPU-h) + S stage 3s smoke (calib_freeze.sh), then A6 full, 3a-3c parallel, 3d;  freeze98 A1-A5 GPU 5 (08:47); A6 fixed by exec_4 (exact torch Viterbi); A0 DONE 400; PI-19 PARK (Q-046: StateTier / ElasticKV; open: KV-only pressure scheduler, state fp32); KEY (A0, 400): W4 costs ~6.8 pts, KV3 ~3, KV2 ~12.5 (report 'PI: A0'): KV headroom at fixed W4 lies below 3 bits. GPU 7: E-0098-s1-part (S1 vs A1/A4/A6 picks; rerun after freeze for A2/A3/A5). GPU 6: E-0098-a6-then-ssmoke (A6 smoke ok; S 3s smoke ok: batch = single bitwise, 4.4x) -> A6 DONE (results/freeze_a6); E-0097 arms 2 and 3 split (new200 on GPUs 6 / 0); S 3a-3d after freeze + A6 end (need A picks). E-0097: tier Tc (Q-045); picks all distinct; arm 4 GPU 1, arm 2 GPU 4 running; arm 3 GPU 2 (07:21); arm 6 GPU 3 (07:34). E-0096 p4 DONE: PACE48 state -19.0 [-25.5,-12.5] at fixed path, all cap (TF dNLL under-predicts magnitude; E-0098 rule kept, see its report): `bash experiments/E-0097/code/launch_arm.sh <pickkey> <gpu>`.
- Method: kit d92ee32 (effort medium; executor sonnet default).
  Site container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. No pid-chained jobs.
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015; Q-018: at least half of freed lanes go to dense; PI-17 and PI-17r rejected, no dense run yet). Primary eval = long input + long output (user 12-10); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- T-4 menu (user 19:55 / 20:00): W4 only (E-0076: W2 and W3 out), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- E-0097 LOCKED (C-0163): long_dnll (arm 4) done: unrelated to short_kl at w2/w3 (Spearman ~0) -> picks will differ; arm-6 pre-switch fixed. Running: new200 kv3 GPU 7 (81/200, slow); exec_6 all-KV2 fp-state uniform on 200 then new200 (GPUs 0/1). Q-043: tier frozen from E-0096 kv3 (Ta) and exec_6 kv2 (Tc) vs FP on the 200 -> then picks (arms 2,3,4,6) and runs.
- G-30: PI-18 / 18r / 18r2 not adopted (last: Codex PARK, Claude REJECT incremental: our knapsack vs our knapsack, no published rival). Joint KV+state now enters via the G-31 baseline table.
  Nothing else new starts before stage 2 ends; running jobs finish.
- Runs (2026-12-10 04:14 UTC; all lanes busy; buffer 0 adopted-untested, 0 locked; dense-search batch gave 0, next dense question from E-0085):
  - E-0090 closed (phase A no-rotation reference: fp 87.0, kv4 65.5, kv3 62.5, kv2 48.5; loss = unfinished).
- Portfolio: last first tests E-0084..E-0093 all on Q-019 / user requests (benchmarks, dense+hybrid stage 2, long-context cells, engine, batch validity).

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0096 CLOSED (audit_1 pass, HOLD): hybrid 4B W4 32K MATH: FP 87.5, KV4 77.0 (+10.5 [5,16]), KV3 78.5, KV2+PACE48 52.5; loss = unfinished thinking on 16-32K items; PACE48 state -19, path 0, rotation -1.5, KIVI-4 TF ~0.
- E-0094 CLOSED (audit_2 pass, HOLD): dense 8B MATH-500 think 16K, modeled budget: knap_long - knapsack +5.0 (T1, lb -0.7), +4.0 (T24c, lb 0.0), -0.7 (T24a, saturated); gain = termination; C-0161 held.
- E-0087 stage 1: hybrid MATH 32K FP 87.5 vs KV2 55 (median 11K vs 22K tokens); GPQA/AIME capped on 4B; dense MATH too easy at 32K, AIME 73 vs 60. -> hybrid MATH 32K (E-0090), dense MATH (E-0089).
- E-0085 (dense 8B, MATH think 16K, n=100): fp16 84 = W4+KV4/3/2 (84-85); knapsack@5.155 74, grid@5.155 67 (cap 17/22%). Dense KV2 free; TF baselines' picks fail long reasoning. E-0088 cancelled (Q-021).
- E-0086: on 4B long thinking, asymmetric clipping costs .10 (cap .26 vs .16); AWQ-only = GPTQ = BF16 -> Q-020 stage-2 recipe AWQ-only.
