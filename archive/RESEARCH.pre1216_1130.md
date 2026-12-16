# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-16 04:3x KST (previous: archive/RESEARCH.pre1216_0430.md)

## Now
- Method in use: none adopted. Candidate for D1: **D = K3 KV (KIVI g128) + per-head DP state allocation** (GGA+PW codec with PW). Dev, unreviewed.
- Evidence (MATH p12 items, 120 items, 4 seeds, paired SE; reading process/readings/E-0128-k3chain):
  - State curve at K3, D vs G (GGA+PW rule) at equal bytes: 9 MB +3.5±1.7, 12 MB +0.2±1.5, 15 MB −0.4±1.9, 20 MB +4.6±1.7. G is non-monotone (72.3 / 77.1 / 76.2 / 74.2), D ~flat (75.8 / 77.3 / 75.8 / 78.8): D's wins sit on G's dips; G20 is our local extension beyond the paper's range. vs the best G at <= equal memory D93 is ~+1.7 (noise).
  - D − PM-KVQ + G state: +6.0±1.7 (82 MB), +9.4±2.0 (93 MB). D93 (92 MB) = KIVI K3/K4 + fp32 state (121-137 MB).
  - KV layout at fixed state (p22): mixed K/V widths − uniform K3 = −1.0±1.6 (93), +1.0±1.6 (82): tie. Above K3 the lever is state bytes (K3 + 20 MB state beats K4 + 7 MB by 36.7±3.4).
  - p12 joint J lost (−0.4 / −3.3) because its DP mixed JSD KV costs with gradient state costs x fitted alpha (PI error, DEC-1216-a); not evidence against joint plans.
- Unit-cost protocol (p25, p24): harness deterministic; unit costs resolve with a W16 (bf16) student vs the original bf16 teacher (SE 4-8x below the W4 student, all positive); same rule for KV and state. Unit rank is length-insensitive (Spearman 0-2K vs later bins 0.95; state 0.92-0.93), but the KV:state cost ratio moves ~3x with length (2.6 at 2-4K, 0.8 at 8-16K). Default from now: short traces (first 2K tokens) for unit costs + a few long traces for the KV:state ratio by length.
- Since 05:00 (dev, MATH, paired SE; readings E-0128-p24, E-0128-p27; results/probes/p26a_tables.md):
  - State allocation score: at equal bytes and 96-group granularity, gradient (Eq. 8) costs beat teacher-forced chunked-JSD costs by 5.7±1.4 (82 MB) / 7.4±1.7 (72 MB), 6 seeds, although the JSD plans have LOWER whole-plan teacher-forced JSD (3-8 SE). Granularity is not the cause; pooled vs per-head gradient +1.8±1.3 / +3.3±1.5 (open).
  - Length (D-126 claim): on 240 fresh items, the best single KV:state plan is best in every length bin at 72/82/93 MB (per-bin choice gain 0.0/0.0/+0.4, CV negative). No evidence the split should move with length on MATH. State cliff ~7 MB (plans at 6.3-6.8 MB collapse to 20-34 %).
  - Best dev plans: 82 MB K3 + pooled-gradient state DG82 79.3 (6 seeds; vs G82 +7.0±1.7, vs D93 +0.6±1.4).
- p28 done: one-score raw gradient joint GJ72/82/93 = 16.2/19.0/46.9 (state 6.8-7.5 MB, at the cliff; KV cost summed over T vs state per snapshot).
- reading E-0128-p29 (PI, Codex reading running): shows whole-plan JSD ranks DW82 < D82 <= DG82 at every stride 128..1 (stride 1 = deployed decode path; gap grows 22->344e-6), opposite to accuracy; cadence (H1), 8/16-bit cost noise (H3, <=8/96 groups move) and memory length (H4, plan level) do not explain the gradient win; free-running DW82 repeats more (14 vs 8/60, ~1.8 SE) and runs longer (+1263+-541 tok). next: transplant test (G-35 candidate, scouts/261216-1044-ABl1 + gate) to find which state groups carry the gap.
- Running: E-0128 p32 (CAK First test, GPUs 0,1,4,7); scout batch 261216-1044-ABl1 (CODEX_ONLY, why-gradient; earlier batch V2Kb stopped on a 3-paper literature slice).
- To raise with the user: D-126 proxy (chunked JSD) mis-ranks state allocations vs accuracy; the length-dependent split claim has no support on MATH.
- Next: after p32 and the why-gradient gate, decide the state score with the user's rule in view; E-0137 revision (comparator = best G at <= D memory, redraw items: e137_math240 is now dev).
- Open decisions: DEC-1216-b, -c, -d.

## Queue
- R: G-32/33/34 KV x state cost model + implementation + tests: PI candidate process/pi_candidates/2612161040_cadence_kl.md (CAK-DP; tiers T0 model validity -> T1 stride-1 KL screen -> T2 MATH dev accuracy -> T3 packed memory/throughput -> T4 preregistered held-out vs KIVI+GGA+PW, PM-KVQ, uniform KV4+S6+EF charged). Gate running on scouts/261216-1019-SkeA (K1 = PI, K2 = codex). p31 runs T0/T2 now (G-33). Valuable -> new experiment prereg. Done when: gate verdict applied and, if valuable, prereg locked.
- E-0137 revision (comparator = best G at <= equal memory; Held fixed line) -> review -> lock -> launch check.
- Length-bin upper-bound test (DEC-1216-b).
- Method-contest prereg for D (PM-KVQ / KIVI / GGA+PW at matched packed memory, MATH + ZebraLogic, long-input guardrail, D3 serving).
- Closed (no adoption): λ picks (E-0124), DP static pick, front ladder, late switch K3-LS20 (E-0132 p3), write-merge, compact GDN state (E-0134), eviction (E-0135), progressive/length-schedule joint (E-0128 p9-p11), per-layer K/V mixing at fixed state (p22).

## Recent
- 12-16 p22-p25: KV layout ties at fixed state; DK12/15 tie G; W16 unit costs; p24 W4-teacher bug caught and redone.
- 12-15 E-0136 p1-p3: per-head state DP beats GGA+PW rule at 7-9 MB (bf16 KV); 12 MB not confirmed.
- 12-15 user D-117..D-126: joint only, K/V separate, chunked proxy, original teacher, no eviction, state contest.
