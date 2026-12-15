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
- Running:
  - E-0128 p24b: W16-student unit sweep (529 cells, 120 traces, bf16 teacher), 352/529 at 04:32, eta ~05:20; then additivity cells (chained), then a follow-up call: costs, one-score joint DP J24 / DJ at 82, 93 MB, accuracy vs D, G. Also compare plans from 0-2K-only costs vs all-length costs.
  - E-0137 (locked rev 3, exec_5 ready): HELD. Comparator G20 is a weak local extension; revise before any data to the dev-selected best GGA+PW plan at <= D's memory, with a `Held fixed:` line (kit ac23571).
- Next (DEC-1216-b): after p24b, the length-bin upper-bound test of the D-126 claim: one joint plan set, cross-split dev items, per-length-bin best plan vs the best common fixed split at several packed-measured budgets; K3, MATH length distribution, W4/uncapped/16K cap named as held-fixed premises or varied.
- Armed wait: `python3 scripts/watch.py --until 04:50`.
- Open decisions: DEC-1216-b (order: p24b -> length-bin test -> E-0137 relaunch).

## Queue
- E-0137 revision (comparator = best G at <= equal memory; Held fixed line) -> review -> lock -> launch check.
- Length-bin upper-bound test (DEC-1216-b).
- Method-contest prereg for D (PM-KVQ / KIVI / GGA+PW at matched packed memory, MATH + ZebraLogic, long-input guardrail, D3 serving).
- Closed (no adoption): λ picks (E-0124), DP static pick, front ladder, late switch K3-LS20 (E-0132 p3), write-merge, compact GDN state (E-0134), eviction (E-0135), progressive/length-schedule joint (E-0128 p9-p11), per-layer K/V mixing at fixed state (p22).

## Recent
- 12-16 p22-p25: KV layout ties at fixed state; DK12/15 tie G; W16 unit costs; p24 W4-teacher bug caught and redone.
- 12-15 E-0136 p1-p3: per-head state DP beats GGA+PW rule at 7-9 MB (bf16 KV); 12 MB not confirmed.
- 12-15 user D-117..D-126: joint only, K/V separate, chunked proxy, original teacher, no eviction, state contest.
