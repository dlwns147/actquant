# E-0193: shrinking KV and state during generation at a fixed memory cap
Goal set by the user 2026-12-24 (CHARTER D1). Consults 1224-0220, 1224-0230 (Codex blind, then on the bound).

## What is known without a run (process/consults/1224-0230/bound.txt)
Text = 634 items (88 MATH, 546 ZebraLogic), one seed. S7 = HX1017 widths + quad + RSR, 7 MB state. Bytes = state + 8.4 MB ring + cached tokens x KV bytes per token (6,656 at 3 bit, 4,608 at 2 bit).
A text that ends before the switch is the same as under the first plan, so its score is known. Longest text 1,543 + 16,384 = 17,927 cached tokens.
- 128 MB: static S7/KV3 89.6, a harmless FP16 -> S7 switch would give 90.2. No room pooled (ZebraLogic +3.5, MATH -17): not tested first.
- 99 MB: only S7/KV2 fits every text (84.2; 98.0 MB). S7/KV3 fits until 12,560 cached tokens: 536 right already secured against 534 for static; 88 texts still open; switch harmless -> 568 (89.6). Room: up to about 5.4 points.
- At 99 MB a static per-layer mix has no slack (4,663 B per token allowed, KV2 needs 4,608), so static S7/KV2 is the best static plan of this menu.

## Step 1: is the room real, and does the order of narrowing matter? (frozen before any output)
Rows: every S7/KV3 text still open at 12,544 cached tokens: 88 of the 634 + 33 more from two extra MATH seeds = 121 rows (code/mk193.py). Run again from the start with the same seeds; tokens before the first switch must equal the old ones (check, reported).
Stored values are really requantized 3 -> 2 bit (code/brk193.py). State fixed at S7. Arms, all within 99 MB at every length:
- BULK: all 8 attention layers at 12,544.
- FWD: one layer each time memory is full (12544, 13056, 13568, 14080, 14720, 15488, 16256, 17152), first attention layer first.
- BWD: the same times, last attention layer first. FWD and BWD are the two ends of a depth order, not candidates: they measure how much order is worth.
References on record: S7/KV3 without a switch (over the cap at the end), static S7/KV2.
Readings (634 items paired, bootstrap 10,000, rng 0; accuracy = right among all, cap = wrong):
1. BULK - static S7/KV2: WIN if >= +3.0 points with CI > 0; NO GAIN if the CI's upper end < +3.0; else OPEN.
2. Order, on the 121 rows clustered by item: ORDER MATTERS if FWD - BWD has a CI off 0; SPREADING HELPS if the mean of FWD and BWD minus BULK has CI > 0. Not off 0 = not shown at this size (about +-10 points), not equal.
3. BULK - no switch, on the 121 rows: the price of the switch. Also tokens after the switch, closing, capped texts, broken answers, read from the texts.
Forecast: BULK 18 of the 88 right (87.4 %, +3.2), no switch 32; FWD and BWD 20-24; order not shown.
What follows: WIN -> step 2, the joint arm: FP16 state / KV3 until 9,833 tokens, S7 / KV3 until 12,544, then KV narrowing, against the best KV-only arm; and the cost that picks the order. NO GAIN -> requantized old values or 2-bit new values? split those two before anything else.
Not claimed: progressive KV narrowing is published (PM-KVQ, 2505.18610); step 1 builds our rival and measures the room. Limits: plan HX1017 was picked with MATH / Zebra accuracy; one model; conversion scratch of one layer is not in the byte count (streamed tiles in a deployment; to be measured).
Budget: 3 arms x about 0.4 GPU-h + smoke.

## Amendment to step 1 (2026-12-24 02:36, after the smoke, before any step 1 output)
- Smoke r1: 32 of 32 layer switches done. But all 4 texts left the recorded tokens about 100-125 tokens after the prompt, long before the first switch (other batch size and GPU type; cause not tested). So "same as the old run until the switch" does not hold for a rerun.
- Now the recorded tokens are FORCED up to 12,544 cached tokens (specs/fork.json, sampler stream kept), then the text runs free. The score of texts that ended earlier stays the recorded one.
- New arm NOSW: same forced tokens, KV stays at 3 bit (over the cap at the end; the reference of reading 3 and the ceiling), replacing the old run's own continuation.
- Reading 1 uses recorded scores for the 546 ended items + this step's 88; static S7/KV2 as recorded.
- Bytes (partner p1): FWD / BWD fit 99 MB only with one KV pool shared by the layers and streamed conversion; not built. They are quality readings until that is measured. BULK needs 100.3 MB in the present padded layout, 98.0-99.0 right-sized, conversion scratch extra.
