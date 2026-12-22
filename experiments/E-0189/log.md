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
- 2026-12-22 21:00 result r1: Smoke: 6 arms x 2 rows x 64 tokens rc 0; plan widths as designed, G7 / DB7 plan files equal E-0168's; nearest (DM 0) and quad (DM 1) paths both run, graph captured
- 2026-12-22 21:04 state: smoke OK. NEXT, as each L40S slot frees (4-job limit): bash experiments/E-0189/code/launch189.sh 07, then 00, 01 .. 06 (one chunk = six arms, ~1.2 h); after all 8: lab.py read, then score189.py results. E-0189 goes before E-0187 P2 / PW (user request).
- 2026-12-22 21:03 run E-0189-r2 started (1 GPU x 1.6 h, code 66b73d201d14af60): main: item chunk 07, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
- 2026-12-22 21:04 run E-0189-r3 started (1 GPU x 1.6 h, code 66b73d201d14af60): main: item chunk 00, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
- 2026-12-22 21:05 run E-0189-r4 started (1 GPU x 1.6 h, code 66b73d201d14af60): main: item chunk 01, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
- 2026-12-22 21:12 run E-0189-r5 started (1 GPU x 1.6 h, code 66b73d201d14af60): main: item chunk 02, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
- 2026-12-22 22:24 run E-0189-r6 started (1 GPU x 1.6 h, code 66b73d201d14af60): main: item chunk 03, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
- 2026-12-22 22:24 run E-0189-r7 started (1 GPU x 1.6 h, code 66b73d201d14af60): main: item chunk 04, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
- 2026-12-22 22:24 run E-0189-r8 started (1 GPU x 1.6 h, code 66b73d201d14af60): main: item chunk 05, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
- 2026-12-22 22:2x r2, r3 read: chunks 07 and 00 complete (6 arms x 88 / 78 rows, rc 0); not scored alone (frozen: all 8 chunks). Chunks 03, 04, 05 launched on L40S, the plan's GPU type (not moved to RTXPro6000: HX / exact rows ran on L40S).
- 2026-12-22 22:2x r4 read: chunk 01 complete (row counts per arm checked), rc 0; not scored alone. Chunk 06 goes in when chunk 02 ends (4 per pool).
- 2026-12-22 22:32 run E-0189-r9 started (1 GPU x 1.6 h, code 66b73d201d14af60): main: item chunk 06, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
- 2026-12-22 22:3x r5 read: chunk 02 complete (rows per arm checked), rc 0; not scored alone. Chunk 06, the last, launched; 03, 04, 05 in the queue.
