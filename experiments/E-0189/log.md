# E-0189 (lab investigation)
- Question: Does adding a 3-bit width to GGA+PW (published menu 2/4/6/8 plus 32 FP16 heads) at the same 7 MB close its gap to the pivot-free Eq. 8 DP and to HX1017, and how much of our earlier +22.7 pp win was the menu versus the forced FP16 heads?
- Goal line: G-80: our per-head state width cost model beats published state methods at equal measured memory
- Budget: 14 GPU-h
- Opened: 2026-12-22 20:45

## Notebook
- 2026-12-22 20:46 review v1 started on plan.md (Codex astra low)
- 2026-12-22 20:48 review v1 answered: 1 (G7M3 on E-0177 MATH) not taken now: its items and rows are on gs15, which the user asked not to use for now; the plan says it does not decompose the +22.7 itself but repeats both endpoints on fresh items. 2 taken: contrast renamed rule gap; CPU fixed-pivot byte DP done (11.38 vs 11.63, pivot-free nominal DP 1.90 vs 1.87): optimizer accounts for at most 0.25 of the 9.8 Eq. 8 gap; 17 of 32 pivots move, wording narrowed. 3 taken: equivalence first, MATH and Zebra separately, interaction reported. ALLOC wording narrowed.
- 2026-12-22 20:48 ideas i1 started, blind, input only: decision=Codex astra -> experiments/E-0189/ideas/i1/<angle>/answer.md; note what you take, set aside and why
- 2026-12-22 20:52 state: smoke (code/smoke189.sh, PART=RTXPro6000) waits for the ideas round and a second plan review (kit gate). User words recorded in goal_sources.
- 2026-12-22 20:51 budget -> 16 GPU-h
- 2026-12-22 20:51 review v2 started on plan.md (Codex astra low)
- 2026-12-22 20:52 review v2 answered: All taken: RESERVE = DB7 - F3 and DOMF = RESERVE - WIDTH added per task as the primary attribution (plan amendment 10, scorer, synthetic test rerun); DOM kept as the operational contrast; the claim that the optimizer's Eq. 8 difference bounds its accuracy effect is dropped. Ideas i1: F3 arm and dominance contrast taken, 120 x 4 seeds not taken (634 fresh items already carry exact and HX rows).
- 2026-12-22 20:52 run E-0189-r1 started (1 GPU x 0.4 h, code 938874852bf4d8fd): smoke: plans, specs, 6 arms x 2 rows x 64 tokens; nearest path and 16-bit heads in the driver
