# E-0196 (lab investigation)
- Question: On maths questions not used so far, with the same strong 2-bit code (KVarN with random signs a block) on both sides and 185 MB of KV, does lowering the stored blocks from 4 bit only when memory is full give more right answers than the best static plan of the same bytes, naturally and with one enforced end?
- Goal line: at equal measured PEAK memory, better long-output accuracy (MATH, ZebraLogic) than the best static plan that fits at the last token AND than progressive KV alone (PM-KVQ style)
- Budget: 40 GPU-h
- Opened: 2026-12-26 12:23

## Notebook
- 2026-12-26 12:23 Opened from E-0195's OPEN result (enforced +2.7 [-1.4, 7.4], natural +4.5 [0.2, 9.2]). Questions: MATH train level 5 not used by any earlier set, drawn as qtopics E-0563 mk_s2_data.py does (same prompt form), about 500 for a half width near 2. To settle in plan.md before any run: ONE dynamic arm fixed beforehand (lowered when full, last widths as SF, 4 > 3 from stored levels, 2 bit = signed() from the STORED values, so deployable), static SF, 4 bit as reference; both endpoints; the state's rounding (FP16) equal in all arms. NEXT: prior k1, then plan.md, codec path for lowered blocks, smoke.
- 2026-12-26 12:27 Prior k1 read whole: GO / GO. Published: the schedule (PM-KVQ), pressure lowering (Downshift), the code (KVarN). Owed and taken as the two arms: static with the same code and final widths; the published idea run with the strong code (D, by age). A searched static plan (MultiAlloc kind) stays owed if D wins. plan.md frozen; items.py: 512 new questions, 130 of 130 recorded prompts rebuilt; drv96.py = drv3 + one branch (rr signed). NEXT: smoke.
- 2026-12-26 12:36 budget -> 64 GPU-h
- 2026-12-26 12:36 Partner p1 read whole, all three points taken (plan.md, Amended): 66 of the 512 first drawn questions had been used before, so new draw against today's scan of every json of this project; signs keyed by logical block, the same in all arms and replays; third arm F (static, first 50 blocks at 4 bit, rest 2 bit, no rewriting) because an exact prefix alone may give the gain. Budget 40 -> 64 for the third arm. Nothing has run. NEXT: items_c.json, specs, smoke.
