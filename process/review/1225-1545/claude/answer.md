# Research review 1225-1545

## Recommendation

**Stop judging the state at a fixed 7 MB and judge it at equal peak memory (state + ring + tokens × KV bytes). The next test is whether a wider, quieter state in layers 8-15, with the forgetting put in, delivers more right answers than HX1017 at the same peak.** Let steps 83 and 84 finish, read step 83 in bytes, and run this in place of the planned 5 MB test.

Three facts on file point there.

1. **At 7 MB the development benchmark has no room left at the cap.**
   - HC scores 94.3 maths / 93.5 puzzles against the uncompressed original's 90.9 / 94.6 (r996, 14:46).
   - A2F, built from the cause without HX1017, equals HC: +0.8 [-0.8, 2.4] by 8,192 and +0.2 [-0.8, 1.3] at the cap (r1009).
   - HCF leads only on speed: +2.05 [0.47, 3.63] by 8,192 and -0.24 at the cap (r1011).
   - What remains at 7 MB is a 1 to 2 point speed contrast, which steps 83 and 84 and the planned fresh-item run all target.

2. **Speed is worth something only as bytes, and state bits are cheap in that unit.** The arithmetic here is mine, from `stop_table.md`.
   - A cached token is 6,656 bytes, so 1 MB of state is about 158 tokens.
   - At 8,192 tokens the peak is about 70 MB, of which the state is 7.
   - Hard items gain roughly 1.5 to 2.2 points per 1,000 tokens (large puzzles 57.6 → 76.5; never-used maths 53.5 → 67.0), which is about 0.2 to 0.35 points per MB.
   - This slope is rough: the large-puzzle endpoints use different readers and the rows differ in seeds.

3. **The measured cost of noise in layers 8-15 is far above that break-even.**
   - Freeing the band gives +8.3 [2.7, 14.0] right by 8,192 in HC and +18.2 [12.9, 23.5] in F1u on the 264 large puzzles (r959).
   - Two extra MB of state must buy about 0.5 to 0.7 points to pay for themselves, so the oracle shows over ten times that.
   - The 5 MB test goes the other way: it frees about 315 tokens, worth under a point on hard items, and can only show how much is lost.

So the cause found today suggests a larger state, with bits in layers 8-15 and forgetting supplied by constants, may be right for the fixed-memory goal. This is state-only work, so it stays inside the E-0193 hold.

## The test

**Step 0, no GPU, when step 83 lands.**
- Convert NM - A2F and NA - A2F into tokens: how many more tokens does A2F need to reach NM's right-by-8,192 rate? Use A2F's own delivery curve on the same items (texts on file to 16,384).
- Report all 634 items and the 264 large puzzles separately.
- If NA - A2F reads NO ROOM (upper bound under +3) and the large-puzzle contrast is also null, skip step 1.

**Step 1, real codec.**
- Build one map, QF: HX1017 or A2 widths with layers 8-15 raised to 6 bits (8 bits as a second arm if cheap), compensation on, F1's forgetting while thinking.
- Run the 634 items, seed 1, to 8,192 tokens with the end rule and own answers.
- Read each arm at equal computed peak: QF's token budget is cut by its extra state bytes ÷ 6,656, about 300 to 400 tokens by my estimate; the exact byte count is the researcher's.
- Compare paired by item against HCF and A2F at 8,192, and again at the peak of 4,096.
- Cost is about that of step 83, roughly 10 to 15 GPU-h. All three Slurm pools showed 0 of 4 in use at 14:45 (`process/status.txt`), so this can run beside steps 83 and 84.

**What each outcome changes.**
- **QF above HCF at equal peak, interval off 0:** the state cost model's objective becomes right answers per peak byte. Next, price band bits against the token slope and let a DP choose the state size per token budget. That is a rule of our own, not a re-ranking at fixed bytes.
- **Level (upper bound under +2):** the state is at its ceiling at 7 MB in both frames. Report the cause as solved, with forgetting plus compensation as the remedy, and ask the user to lift the hold, since KV is 55 of the 70 MB.
- **QF below:** noise at 3 to 4 bits is already cheap enough once forgetting is supplied, and the oracle gain needed FP32. Same report as the level case.

## Against continuing, and the strongest alternative

**Continuing (steps 83, 84, then HCF against HC on never-used items).** Finish 83 and 84; they are valid and cheap. Three cautions:
- Step 83's own forecast (NM +2.5, NE +1.5, one seed) will most likely read OPEN on place. Its useful numbers are NM and NA against A2F, especially on large puzzles.
- Step 84's contrast is diluted because 75 and 87 of the 187 heads are shared with A2F (`plan.md`, step 84).
- The fresh-item run as planned registers only HCF against HC. HCF carries HX1017's accuracy-picked widths, so it cannot answer the user's 12-24 04:04 criterion that a rule from the cause builds as good a plan without accuracy. Register A2F against HC as noninferiority in the same run, with the same HC seeds.

**Strongest alternative nobody has measured: the KV side at equal peak.** KV 3 → 2 bit lost 14.9 points and removing the score gain returned 11.6 (E-0193 r27, as cited in the last review). It is the largest byte lever and is on hold by the user's order. The cheapest observation is the user's answer. They wrote at 12:58, so a short report now is timely: say the cause is found on development (A2F = HC, lower bounds -0.8), that the never-used check is pending, and ask about the hold.

I made no literature search this round. The recommendation rests on the project's own numbers, and the published neighbours are as the log records them (prior k18, 11:27).

## Progress

**Six hours (09:45 to 15:32).** About 75 runs, steps 76 to 84. The last review's endpoint change was adopted at once and paid off.
- **Delivery curves (09:50, records only):** the speed gap is a gap in delivered right answers. On large puzzles by 8,192, switch - HC is -8.3 on development and -18.2 on never-used; at the cap it is -3.4 and -6.1.
- **Step 74a (r932):** the band's error delays the solution itself, not only the stop (+5.1 [2.9, 7.2] in hand earlier).
- **Step 76 (r955):** 'Wait' is mostly a symptom, frozen label PART, and the line was ended with no price built.
- **Step 77 (r959):** with the band's error gone the two maps are level (51.5 / 50.8), and HC itself loses 8.3 to it. Development and never-used disagree in size (+1.5 against +18.2).
- **Step 78 (r964):** forgetting put in by constants takes A2 from 37.4 to 60.6 closed by 4,096. HCF equals A2F, so the gain is the forgetting, not the widths.
- **Step 79 (r979):** "noise that lasts" was withdrawn. Fast heads matter as much (+8.2 against +5.9).
- **Step 80 (r1009, r1011):** forgetting is worth +9.9 by 8,192 and +3.3 at the cap on the same widths. A2F equals HC, and the published slowest-heads rule harms (-4.5 at the cap).
- **ref82 (r996):** the first reference for the uncompressed original shows the ceiling.
- Three overstatements were caught by partners and withdrawn within the hour (p33, p34, p35).

**Three days.**
- 12-22: local fidelity does not predict completion.
- 12-23: the write law matters more than widths.
- 12-24: forgetting helps thinking and harms answering; the switch meets the rule against deployed HX1017 on never-used items (r853).
- 12-25: the cause is two parts, forgetting while thinking and noise in layers 8-15. A plan built from it without HX1017 equals compensated HX1017 on development.

**What the last direction's test established and left open.**
- Established: the right endpoint; forgetting as a cause in right answers; the middle-band error as the F1-to-HC gap at 8,192.
- Open: whether noise still costs once forgetting is supplied (step 83) and whether the particular heads matter (step 84).
- Never tested: anything in bytes. The 09:49 choice said "and as bytes", but the tables stayed in tokens at a fixed 7 MB.
- Also untested: A2F on never-used items, a one-store measured peak, and the owed rivals (GGA+PW and STEPQuant widths with the same forgetting).

**Root cause of the stall.** It is not ideas or speed; this window was fast and well controlled. The frame "equal state bytes at 7 MB" has run out of headroom, and each further mechanism step now resolves a smaller contrast there. The frame the user set on 12-24 02:20 is fixed memory with growing tokens, and it has not been applied to the state. In that frame the day's findings point the other way from the planned 5 MB test.

## Uncertainties

- The slope and break-even are my arithmetic from `stop_table.md` and r959. Bytes are computed, not measured.
- The +8.3 comes from an FP32 oracle without forgetting supplied. How much 6-bit real-codec heads recover is unknown; the per-write noise sizes above 3 bits are guesses (`plan.md`, step 79). Step 83 measures the with-forgetting ceiling first.
- The band effect is uneven across sets (development +1.5, never-used +18.2) and partly timing rather than solving (p33).
- The extra bytes for QF are my rough estimate.
- I read `log.md`, `plan.md`, `stop_table.md`, the goal files and `last.md`. I opened no raw step tables and ran nothing. Steps 83 and 84 were unread at the cutoff.

```review
direction: {next: "Let steps 83 and 84 finish; read step 83 in tokens and bytes; then, in place of the 5 MB test, run a real-codec map with layers 8-15 at 6 bits (8 as a second arm) plus forgetting while thinking, and compare right answers with HCF and A2F at equal computed peak memory. Register A2F vs HC noninferiority beside HCF vs HC in the never-used run. Report to the user that the cause is found on development and ask about the E-0193 hold.", why: "At 7 MB the benchmark is at the original's ceiling and only 1-2 point speed contrasts remain; speed matters as KV bytes, 1 MB of state is only about 158 tokens, and the oracle cost of band noise is over ten times the break-even, so the fixed-memory goal may want a larger, quieter state, not a smaller one.", evidence: "E-0194 log.md: r996 HC 94.3/93.5 vs original 90.9/94.6; r1009 A2F - HC +0.8 [-0.8, 2.4] / +0.2 [-0.8, 1.3], A2F - A2u +9.9 / +3.3; r1011 HCF - HC +2.05 [0.47, 3.63] / -0.24; r959 band freed +8.3 [2.7, 14.0] in HC, +18.2 in F1u on 264 large puzzles; r979 fast-head noise +8.2; stop_table.md 6,656 B per token, state 7.0 MB, 70 MB at 8,192, hard items 57.6 -> 76.5 and 53.5 -> 67.0", test: "Step 0, no GPU: tokens A2F needs to match NM and NA right-by-8,192 from step 83, all 634 and the 264 large puzzles. Step 1: QF (band at 6 bits + forgetting, real codec) vs HCF and A2F, 634 items, seed 1, each read at equal computed peak (QF's token budget cut by extra state bytes / 6,656), paired by item", cost: "0 GPU-h for step 0; about 10-15 GPU-h for step 1 (estimate, as step 83); idle Slurm pools allow it beside steps 83 and 84", decide: "if QF is above HCF at equal peak with its interval off 0 then make right answers per peak byte the state cost model's objective and let a DP choose state size per token budget; otherwise (level or below, or step 83 reads NO ROOM) report the cause as solved with forgetting plus compensation as the remedy, drop the 5 MB test, and ask the user to lift the hold for the KV side"}
blockers: []
```
