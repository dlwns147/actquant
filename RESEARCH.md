# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-16 11:3x KST (previous: archive/RESEARCH.pre1216_1130.md)

## Now
- Method in use: none adopted. Dev candidate for D1: K3 KV (KIVI g128) + per-head/group DP state (GGA+PW codec). Best dev plan DG82 (82 MB, K3 + pooled-gradient state 9.08 MB) 79.3 (6 seeds; vs G82 +7.0±1.7, vs D93 +0.6±1.4).
- State contest (our DP vs GGA+PW paper rule; same codec, same Eq. 8 cost + WikiText 32x2048 calibration, bytes within 0.1 %, same KV): 82 MB (K3 KV) DG82 79.5 vs G82 73.0 +6.5±1.3 (8 seeds, batches +8.1/+4.8); 93 MB DG93 vs G93 +0.2±1.7 (tie, no state loss there); state-only bf16 KV (E-0136 p3, new items): 7 MB +16.2±2.9, 9.09 MB +4.2±2.3, 12 MB +2.2±1.8, ZebraLogic 7 MB +3.3±1.4 / 12 MB -1.2±3.2. Gain sits in capped (long) items.
- Comparison rule (G-38, process/memory.md): every line states differs/same; bundles get no single-factor credit.
- Facts (MATH p12 dev, paired SE):
  - State score: the 'gradient beats JSD' gap is a CALIBRATION-CORPUS effect, not the score: WikiText-calibrated plans (Eq. 8 DG82 78.5, JSD J_wiki 77.7) vs MATH-calibrated (G_math 74.4, DW82 74.4), seeds 6-9 matched jobs, replicating p35 (seeds 0-3); score effect within a corpus ~0. Job-level noise tau ~3.6 pt (p39). p42 locates the groups.
  - KV score (p33 step 4): JSD KV plan ties uniform K3 (0.0±1.4); Eq. 8 KV plan −6.5±2.0.
  - Length: best single KV:state plan is best in every length bin at 72/82/93 MB (p26A); state cliff ~7 MB.
  - One-score raw gradient joint collapses (p28, KV cost summed over T starves state).
- Joint result (18:0x: 82 MB win replicated, 12 seeds +2.6±1.2; p47 done, results/probes/p47.md): 128 real windows fixed the p44/p46 collapse (sample size was the cause). One-score JSD joint DP: 82 MB AQJ82s 80.8 at measured mean peak 75.1 MB vs DG82 78.5 at 77.9 MB (+2.4±1.3 over 8 seeds, less memory); 72 MB AQJ72s 69.8 (73.2 MB) vs JG72 76.9 (70.5 MB) -7.1±1.75 (fails the 2-SE stop rule; 9/16 KV units at 2 bit); 93 MB AQJ93s 76.0 (89.5 MB) vs D93 79.2 (91.2 MB) -3.1±1.9. Additivity: unit sums over-predict whole JSD at stride 128 (ratio 0.61-0.76) and under-predict at stride 1 (1.06-1.46), ratio differs by plan.
- p48 (JSD part, 18:1x): stride-1 whole JSD ranks the 9 arms like accuracy better (Spearman 0.72 vs 0.45 at s128); 72 MB JSD loss sits in the KV plan (X72kv +3.6±0.6 vs X72st +0.3±0.4 at s1); 3-bit KV floor infeasible at 70.5 MB. p48 accuracy (X72kv, X72st, A72f3 at 78 MB, A93f3) ~19:10. Running: p49 (DEC-1216-i) = stride-1 unit tables -> joint DP S72/S82/S93 at measured peaks 70.5/77.9/91.2 -> accuracy; it also finishes p48.
- New (11:4x): p34 W16 traces keep the JSD ranking (DW82 < DG82); p36 DG82 = fp32-state ceiling at 82 MB (−1.5±1.8) -> 82 MB has no state headroom; C72 waits for a GPU.
- Cause hypotheses for DG82 > DW82 (G-39), each with its test: rejected - cadence, 8/16-bit noise, plan-level memory length (p29), trace source for whole-plan JSD (p34 1-2); running - tail/flip/EOS (p33), W16-trace plan accuracy (p34 3-4), score x corpus (p35), items/cap share, on-policy drift, teacher-token direction, W4 interaction, state range growth, PW queue (p37, GPU 5).
- p39 jobs queued on GPU 5 after the p37 chain (~2 GPU-h); when its jobs end -> follow-up executor runs code/p39_div.py + code/ana_p39.py and writes p39.md (scripts parse-checked only).
- p46 follow-up (PI, 16:1x): costs use strided JSD (stride 128); state error grows with re-quantization count (p29: whole JSD x4-5 from s128 to s1) while KV does not, so the KV:state exchange rate may shift at the deployed stride 1 -> after p46 step 2, measure 4-6 whole plans at stride 1 and rescale state unit costs by the measured s1/s128 ratio before the final DP if the split changes.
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
