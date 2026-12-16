# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-16 11:3x KST (previous: archive/RESEARCH.pre1216_1130.md)

## Now
- Method in use: none adopted. Dev candidate for D1: K3 KV (KIVI g128) + per-head/group DP state (GGA+PW codec). Best dev plan DG82 (82 MB, K3 + pooled-gradient state 9.08 MB) 79.3 (6 seeds; vs G82 +7.0±1.7, vs D93 +0.6±1.4).
- Comparison rule (G-38, process/memory.md): every line states differs/same; bundles get no single-factor credit.
- Facts (MATH p12 dev, paired SE):
  - State score: DG82 − DW82 +5.7±1.4, JG72 − JW72 +7.4±1.7. differs: score AND calibration corpus (Eq. 8 WikiText-2 vs JSD on W4-generated MATH traces) AND student precision; same: KV plan, state bytes, 96 groups, codec. Whole-plan teacher-forced JSD ranks the other way at every stride 128..1 (p29; reading process/readings/E-0128-p29). Cause open.
  - KV score: no matched test exists (JW72 > D72 withdrawn: bundle of KV layout, both scores, bytes, D72 real peak 79 MB). KV layout at fixed state ties (p22).
  - Length: best single KV:state plan is best in every length bin at 72/82/93 MB (p26A); state cliff ~7 MB.
  - One-score raw gradient joint collapses (p28, KV cost summed over T starves state).
- Running:
  - p33 (GPU 2): per-token logit signature of KV-only vs state-only error (tail, flips, EOS, position) + matched KV-score arm (G-36).
  - p34 (GPUs 0, 4): JSD with traces from the ORIGINAL bf16 model (G-37): whole-plan JSD rerank, re-measured state units, DW16_82 accuracy vs DG82. differs from DW82: trace source only.
  - p32 CAK First test STOPPED 12:2x (not on the cause path); GPUs 1, 7 -> p35.
  - Gate 261216-1044-ABl1 done: K1, K2 valuable (Codex strong / Claude moderate), objections on the test -> First tests: p35 (K2 stage 0: 2x2 score x corpus, MATH-train W16 traces) and p36 (K1 headroom: fp32-state ceilings at 72/82 MB), launching on free lanes / Slurm A100-H200.
- New (11:4x): p34 W16 traces keep the JSD ranking (DW82 < DG82); p36 DG82 = fp32-state ceiling at 82 MB (−1.5±1.8) -> 82 MB has no state headroom; C72 waits for a GPU.
- Cause hypotheses for DG82 > DW82 (G-39), each with its test: rejected - cadence, 8/16-bit noise, plan-level memory length (p29), trace source for whole-plan JSD (p34 1-2); running - tail/flip/EOS (p33), W16-trace plan accuracy (p34 3-4), score x corpus (p35), items/cap share, on-policy drift, teacher-token direction, W4 interaction, state range growth, PW queue (p37, GPU 5).
- p39 jobs queued on GPU 5 after the p37 chain (~2 GPU-h); when its jobs end -> follow-up executor runs code/p39_div.py + code/ana_p39.py and writes p39.md (scripts parse-checked only).
- To raise with the user: D-126 proxy (chunked JSD) mis-ranks state plans vs accuracy; no length-dependent split gain on MATH.
- Next: p34 + p33 results -> Result readings -> state score decision; gate verdicts -> First test; E-0137 revision (comparator best G at <= D memory; redraw items).
- Open decisions: DEC-1216-b, -c, -d.

## Queue
- R: G-32/33/34 KV x state cost model + implementation + tests: PI candidate process/pi_candidates/2612161040_cadence_kl.md (CAK-DP; tiers T0 model validity -> T1 stride-1 KL screen -> T2 MATH dev accuracy -> T3 packed memory/throughput -> T4 preregistered held-out vs KIVI+GGA+PW, PM-KVQ, uniform KV4+S6+EF charged). (G-33). Valuable -> new experiment prereg. Done when: gate verdict applied and, if valuable, prereg locked.
- E-0137 revision (comparator = best G at <= equal memory; Held fixed line) -> review -> lock -> launch check.
- Length-bin upper-bound test (DEC-1216-b).
- Method-contest prereg for D (PM-KVQ / KIVI / GGA+PW at matched packed memory, MATH + ZebraLogic, long-input guardrail, D3 serving).
- Closed (no adoption): λ picks (E-0124), DP static pick, front ladder, late switch K3-LS20 (E-0132 p3), write-merge, compact GDN state (E-0134), eviction (E-0135), progressive/length-schedule joint (E-0128 p9-p11), per-layer K/V mixing at fixed state (p22).

## Recent
- 12-16 p22-p25: KV layout ties at fixed state; DK12/15 tie G; W16 unit costs; p24 W4-teacher bug caught and redone.
- 12-15 E-0136 p1-p3: per-head state DP beats GGA+PW rule at 7-9 MB (bf16 KV); 12 MB not confirmed.
- 12-15 user D-117..D-126: joint only, K/V separate, chunked proxy, original teacher, no eviction, state contest.
