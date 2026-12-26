# E-0198 plan (frozen 2026-12-26 18:5x, before any output)
**Why.** User 12-26: no more comparing of allocations; root cause and a solution. Accuracy on record (E-0197, 60 MB, natural): lowered when full (AL) 42.0, first blocks at 3 bit (PF) 39.5, last blocks at 3 bit, same bytes (PE) 30.2, all 2 bit (AS) 30.7. A law must say why PF is near AL and PE is not. "Damage adds up with time at low width" alone says the opposite: AL holds 3 bit everywhere for about 80 % of the text, PF does not, so AL should be far better than PF.

**Law to be tested.** damage = sum over later tokens t, over blocks b at the low width at t, of error(b) x read(t, b). Published in part: read x error (Geodesia-KV 2608.23599, RDKV 2605.08317), gradient x error (PM-KVQ 2505.18610), lowering when full (PM-KVQ), profiled order (Downshift 2612.18060). Not found published: a check that it orders static and lowered-when-full plans.

**Step 1, no accuracy, no new driver: does damage on a FIXED text show the order at all?** The 128 whole right texts of the exact state (E-0191 t96: 32 maths, 96 puzzles; thinking and answer), every token forced on the deployed path (E-0197/code/joint197.py, state HX1017 + its constants, signed 2-bit code). Texts of fewer than 16 blocks at their end are left out. Every text has its OWN cap with m = round(.42 N) blocks of N at 3 bit at its last token (E-0197's median share), so memory binds in the same way in every text. Arms: R3 all 3 bit (reference, over the cap), AS, PF first m, PM middle m (starts at (N - m) // 2), PE last m, AL lowered when full.
Same: text, state plan, constants, codes, batch. Differs: only which blocks hold 3 bit at each moment (and AL's second coding, 3 -> 2).
Measured per text against R3: loss of log p of the text's own tokens while thinking (main), and by thirds of the text; probability lost at sure answer tokens (slip) and change of log-odds of </think> at its place, beside it. Paired bootstrap over texts.
**Reading (read198.py), main measure:**
- FIXED TEXT SHOWS THE ORDER: PE - PF has its interval above 0 and |PF - AL| is under half of PE - PF. Then step 2.
- SUMMED DAMAGE IS NOT IT: PE - PF above 0 but PF - AL at least half of it. The law with plain adding over time is refuted as a price of accuracy; the thirds say when accuracy listens. No plan is derived from it.
- NOT SEEN: PE - PF not above 0. The first-block advantage is not damage at given text; it arises in the model's own continuation. The law is dropped as posed.
Forecast: the second (AL loses little until the last fifth of the text, PF from the start).
**Step 2, only after the first reading:** measure error(b) and read(t, b) on the same runs, fit nothing on PM; the law must predict PM's damage and the thirds of every arm, against (a) read mass alone, (b) position alone, (c) PM-KVQ's gradient x error. Only then a schedule is derived and tested once in accuracy.
**Limits.** Right texts of the exact state only, all of which end; one model; fixed text cannot show loops or a missing end. Bytes by ledger.
**Budget** step 1: 12 forced runs, about 3 GPU-h; 12 in all.
