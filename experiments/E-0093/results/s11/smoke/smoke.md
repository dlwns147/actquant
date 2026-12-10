# E-0093 step 11 smoke (rule (a): rotate kept channels, kept-width packed storage)

Run: `accept93sp2.py --cfg knap5.155 --Bs 1,8 --ntok 64` on GPU 6, foreground, 127 s, rc 0. Log `smoke_knap.log`, summary `knap5.155_summary.json`.
The first try failed with rc 1 because the built prompt items had no `idx` key (engine93x.run seeds with it). The fix added `idx`, and the rerun passed.
Test prompt lengths: 182, 532, 682, 953, 1229, 1602, 2263, 3021 (7 of 8 > 512). Each prompt is consecutive MATH problems joined until it reaches a target length.

| check | expected | actual | tolerance |
|---|---|---|---|
| masks (packed sp2 vs fake93k vs old engine93x fake) | equal | 288 / 288 layer-prompts equal | exact |
| stored K, dequantized + un-rotated + scattered, vs fake93k buffer | bitwise | exact fraction 1.0, max abs 0.0 (288 cases) | exact |
| stored V, same | bitwise | exact fraction 1.0, max abs 0.0 | exact |
| pruned channels zero in both | yes | yes (272 K-pruned / 104 V-pruned layer-prompts) | exact |
| B1 vs B8 logits | bitwise | bitwise on 8 x 64 steps | exact |
| packed vs fake logit gap, 64 steps | small (step 10: max 0.75-2.03 over 64 steps) | max 0.69-1.50, median 0.25-0.38 | — |
| argmax disagreements | only at ties | 9, all with fake top-1 margin 0.0 | — |
| NaN | none | none | — |
| KV bytes per token (packed region) vs formula | within 2 % | 20,260 vs 19,480 B = +4.0 % (see below) | 2 % |

**Known-answer contrast (KV bytes).** `code/kvbytes93.py` predicts the stored layout from the per-layer bits, groups and kept widths. It gives 20,260 B/token, equal to the measured buffer bytes (20,260). The difference to the formula splits exactly as follows:
- 3-bit K word padding: 600 B. 10 codes per int32 means 13 words per 128 tokens, i.e. 52 B where the formula counts 48.
- V word padding: 64 B.
- Partial V scale groups: 116 B. The formula counts dv / vg fractional groups.

Without the 3-bit padding the ratio is 1.006.
The 128-wide rule of step 10 would store 25,248 B/token (formula, unpruned). So pruning now cuts the stored bytes by 19.8 %.

Code hash (sorted code/ files excluding __pycache__, after the smoke; only lane93sp2.sh and kvbytes93.py were added after it): `08d5a36fab63458334f06928ca05bbb07067764fda9e4f5bb8b319a9e8f5b3a1`.

## Re-smoke after the queue() fix (`smoke2_knap.log`, summary `../smoke2/knap5.155_summary.json`)
knap7, 32 tokens, B 1 / 24 with refilled fillers (130-1500 tokens), 109 s, rc 0.
- B1 vs B24: bitwise on 8 x 32 steps.
- Storage: bitwise on 288 layer-prompts.
- Gap max 0.69-1.19.

Code hash for lane2: `75f925b1f52a80a63e4e891c4358ce6017254793aeb714975bccfdb5b05cc9f4`.
