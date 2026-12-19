# E-0170 fin: locked analysis on stored rows (MATH, ZebraLogic; RULER not measured)

## Answer

**Flag on MATH + ZebraLogic only: useful gain for quad.** quad beats DB7 on MATH by +16.3 pp (95 % CI 14.0 to 18.5) and has no resolved loss on ZebraLogic (+2.3 pp, CI −0.8 to +5.5). RULER is "not measured (deferred by the user, G-99)".

The locked script itself prints `unresolved`. Its flag needs a RULER loss check, and that input is empty. The `useful gain` flag above is the rule from the call prompt (MATH and ZebraLogic only), not the script's output. Both are recorded.

Against the frozen prediction (quad +1 to +5 pp on MATH, fewer caps): the direction is right and the size is not. +16.3 pp is about 3x the top of the predicted range. The rival (±2 pp) is excluded on MATH. Caps fell from 46.5 % to 28.7 %, as predicted.

Most of the gain is fewer 16,384-token caps, since a capped generation counts as wrong. Among finished items the arms are level on MATH (DB7 97.4 %, quad 96.0 %, iid 96.1 %). I did not test whether the fewer caps come from less error build-up or from shorter or cleaner generations.

| task (items x 2 seeds) | arm | accuracy % | capped % | acc. among finished % |
|---|---|---|---|---|
| MATH (930) | DB7 | 52.15 | 46.45 | 97.39 |
| MATH | quad | 68.44 | 28.71 | 96.00 |
| MATH | iid | 64.03 | 33.39 | 96.13 |
| ZebraLogic (546) | DB7 | 68.41 | 29.85 | 97.52 |
| ZebraLogic | quad | 70.70 | 17.49 | 85.68 |
| ZebraLogic | iid | 64.65 | 21.06 | 81.90 |

Item-clustered 95 % intervals, in percentage points:

| task | contrast | accuracy diff | capped-share diff |
|---|---|---|---|
| MATH | quad − DB7 (primary) | +16.29 [14.03, 18.49] | −17.74 [−19.95, −15.54] |
| MATH | iid − DB7 | +11.88 [9.68, 14.09] | −13.06 [−15.16, −10.91] |
| MATH | quad − iid | +4.41 [2.53, 6.29] | −4.68 [−6.51, −2.85] |
| ZebraLogic | quad − DB7 (primary) | +2.29 [−0.82, 5.50] | −12.36 [−14.74, −10.07] |
| ZebraLogic | iid − DB7 | −3.75 [−6.68, −0.73] | −8.79 [−11.17, −6.59] |
| ZebraLogic | quad − iid | +6.04 [3.02, 9.07] | −3.57 [−5.13, −1.92] |

- iid, the control, also beats DB7 on MATH (+11.9 pp). It has a resolved loss on ZebraLogic (−3.8 pp). Part of the MATH gain is therefore not specific to the quad schedule. Quad adds +4.4 pp on MATH and +6.0 pp on ZebraLogic over iid.
- On ZebraLogic, accuracy among finished items drops for quad (97.5 to 85.7) and iid (81.9) because far fewer long, hard items hit the cap. The finished sets differ between arms, so this column is not a like-for-like accuracy.

## Checks
- Lock hashes: the code files, plan_DB7.pt and the three manifests match LOCK170.json (checked by sha256 on gs15). `analysis170.py --selftest` printed SELFTEST OK.
- Rows: 930 (MATH) and 546 (ZebraLogic) items per seed, both seeds, for DB7, quad and iid. Item ids are identical across arms, with 0 duplicates.
- DB7 rows came from /SSD/actquant_rloop/E-0169/p4/score. The file names matched `pu_DB7_*`, so no mapping was needed.
- `collect170.py` asserts RULER completeness, so the unchanged script refused to write rows. No locked file was changed. The adapter is `code/fin/collect170_noruler.py`, which differs by one line: the RULER check becomes `dup == 0`.

## Commands (gs15, aqrl_main, /SSD/actquant_rloop/E-0170)
```
source code/env170e.sh; python3 code/analysis170.py --selftest
python3 code/collect170.py <E-0169/p4/score> <E-0170/p3/score> p3/rows170.jsonl p3/ruler170.jsonl --check
python3 code/fin/collect170_noruler.py <same args> (no --check)
: > p3/ruler_empty170.jsonl
python3 code/analysis170.py p3/rows170.jsonl p3/analysis170.json p3/ruler_empty170.jsonl
```
Copies: results/fin/analysis170.json, results/fin/rows170.jsonl.gz. Generation used 0 GPU-h.
