## Per model x task x L x arm

| model | task | L | arm | n | score | score_raw (no cap rule) | tok mean | tok med | cap | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | vt | 16384 | fp16 | 1 | 1.000 | 1.000 | 17 | 17 | 0.00 | {'correct': 1} |
| dense | vt | 16384 | knap5.155 | 1 | 1.000 | 1.000 | 17 | 17 | 0.00 | {'correct': 1} |
| dense | vt | 32768 | fp16 | 1 | 1.000 | 1.000 | 17 | 17 | 0.00 | {'correct': 1} |
| dense | vt | 32768 | knap5.155 | 1 | 0.000 | 1.000 | 60 | 60 | 1.00 | {'capped': 1} |
| dense | mk3 | 16384 | fp16 | 1 | 1.000 | 1.000 | 37 | 37 | 0.00 | {'correct': 1} |
| dense | mk3 | 16384 | knap5.155 | 1 | 1.000 | 1.000 | 37 | 37 | 0.00 | {'correct': 1} |
| dense | mk3 | 32768 | fp16 | 1 | 1.000 | 1.000 | 38 | 38 | 0.00 | {'correct': 1} |
| dense | mk3 | 32768 | knap5.155 | 1 | 1.000 | 1.000 | 38 | 38 | 0.00 | {'correct': 1} |
| dense | qa1 | 16384 | fp16 | 1 | 1.000 | 1.000 | 10 | 10 | 0.00 | {'correct': 1} |
| dense | qa1 | 16384 | knap5.155 | 1 | 1.000 | 1.000 | 10 | 10 | 0.00 | {'correct': 1} |
| dense | qa1 | 32768 | fp16 | 1 | 1.000 | 1.000 | 10 | 10 | 0.00 | {'correct': 1} |
| dense | qa1 | 32768 | knap5.155 | 1 | 1.000 | 1.000 | 10 | 10 | 0.00 | {'correct': 1} |
| dense | qa2 | 16384 | fp16 | 1 | 0.000 | 0.000 | 8 | 8 | 0.00 | {'wrong_label': 1} |
| dense | qa2 | 16384 | knap5.155 | 1 | 0.000 | 0.000 | 20 | 20 | 1.00 | {'capped': 1} |
| dense | qa2 | 32768 | fp16 | 1 | 0.000 | 0.000 | 8 | 8 | 0.00 | {'wrong_label': 1} |
| dense | qa2 | 32768 | knap5.155 | 1 | 0.000 | 0.000 | 8 | 8 | 0.00 | {'wrong_label': 1} |
| dense | qa3 | 16384 | fp16 | 1 | 1.000 | 1.000 | 11 | 11 | 0.00 | {'correct': 1} |
| dense | qa3 | 16384 | knap5.155 | 1 | 0.000 | 0.000 | 11 | 11 | 0.00 | {'wrong_label': 1} |
| dense | qa3 | 32768 | fp16 | 1 | 0.000 | 0.000 | 11 | 11 | 0.00 | {'wrong_label': 1} |
| dense | qa3 | 32768 | knap5.155 | 1 | 0.000 | 0.000 | 11 | 11 | 0.00 | {'wrong_label': 1} |
| dense | html_0.5k | 16384 | fp16 | 2 | 0.500 | 0.500 | 755 | 755 | 0.50 | {'perfect': 1, 'capped': 1} |
| dense | html_0.5k | 16384 | knap5.155 | 2 | 0.500 | 0.500 | 755 | 755 | 0.50 | {'perfect': 1, 'capped': 1} |
| hybrid | vt | 16384 | fp | 1 | 1.000 | 1.000 | 16 | 16 | 0.00 | {'correct': 1} |
| hybrid | vt | 16384 | kv4 | 1 | 1.000 | 1.000 | 16 | 16 | 0.00 | {'correct': 1} |
| hybrid | vt | 32768 | fp | 1 | 0.000 | 1.000 | 60 | 60 | 1.00 | {'capped': 1} |
| hybrid | vt | 32768 | kv4 | 1 | 1.000 | 1.000 | 17 | 17 | 0.00 | {'correct': 1} |
| hybrid | mk3 | 16384 | fp | 1 | 1.000 | 1.000 | 36 | 36 | 0.00 | {'correct': 1} |
| hybrid | mk3 | 16384 | kv4 | 1 | 1.000 | 1.000 | 36 | 36 | 0.00 | {'correct': 1} |
| hybrid | mk3 | 32768 | fp | 1 | 1.000 | 1.000 | 39 | 39 | 0.00 | {'correct': 1} |
| hybrid | mk3 | 32768 | kv4 | 1 | 1.000 | 1.000 | 39 | 39 | 0.00 | {'correct': 1} |
| hybrid | qa1 | 16384 | fp | 1 | 1.000 | 1.000 | 14 | 14 | 0.00 | {'correct': 1} |
| hybrid | qa1 | 16384 | kv4 | 1 | 1.000 | 1.000 | 14 | 14 | 0.00 | {'correct': 1} |
| hybrid | qa1 | 32768 | fp | 1 | 1.000 | 1.000 | 10 | 10 | 0.00 | {'correct': 1} |
| hybrid | qa1 | 32768 | kv4 | 1 | 1.000 | 1.000 | 11 | 11 | 0.00 | {'correct': 1} |
| hybrid | qa2 | 16384 | fp | 1 | 0.000 | 0.000 | 8 | 8 | 0.00 | {'wrong_label': 1} |
| hybrid | qa2 | 16384 | kv4 | 1 | 0.000 | 0.000 | 8 | 8 | 0.00 | {'wrong_label': 1} |
| hybrid | qa2 | 32768 | fp | 1 | 1.000 | 1.000 | 8 | 8 | 0.00 | {'correct': 1} |
| hybrid | qa2 | 32768 | kv4 | 1 | 1.000 | 1.000 | 8 | 8 | 0.00 | {'correct': 1} |
| hybrid | qa3 | 16384 | fp | 1 | 0.000 | 0.000 | 11 | 11 | 0.00 | {'wrong_label': 1} |
| hybrid | qa3 | 16384 | kv4 | 1 | 1.000 | 1.000 | 11 | 11 | 0.00 | {'correct': 1} |
| hybrid | qa3 | 32768 | fp | 1 | 0.000 | 0.000 | 11 | 11 | 0.00 | {'wrong_label': 1} |
| hybrid | qa3 | 32768 | kv4 | 1 | 0.000 | 0.000 | 11 | 11 | 0.00 | {'wrong_label': 1} |
| hybrid | html_0.5k | 16384 | fp | 2 | 0.471 | 0.471 | 544 | 544 | 0.00 | {'missing_rows': 1, 'wrong_rows': 1} |

## gap(arm) = FP - arm per output tier (paired bootstrap 95% over items; tier pools its tasks)

| model | L | tier | arm | n | FP | arm | gap | 95% |
|---|---|---|---|---|---|---|---|---|
| dense | 16384 | short | knap5.155 | 5 | 0.800 | 0.600 | +0.200 | [+0.000, +0.600] |
| dense | 16384 | medium | knap5.155 | 2 | 0.500 | 0.500 | +0.000 | [+0.000, +0.000] |
| dense | 32768 | short | knap5.155 | 5 | 0.600 | 0.400 | +0.200 | [+0.000, +0.600] |
| hybrid | 16384 | short | kv4 | 5 | 0.600 | 0.800 | -0.200 | [-0.600, +0.000] |
| hybrid | 32768 | short | kv4 | 5 | 0.600 | 0.800 | -0.200 | [-0.600, +0.000] |

## Change of the gap between tiers (gap(later) - gap(earlier); each tier resampled on its own)

| model | L | arm | tiers | diff | 95% |
|---|---|---|---|---|---|
| dense | 16384 | knap5.155 | short -> medium | -0.200 | [-0.600, +0.000] |

## html_to_tsv by output position (recall of the first / second half of the gold rows)

| model | task | L | arm | first half | second half | precision | recall |
|---|---|---|---|---|---|---|---|
| dense | html_0.5k | 16384 | fp16 | 0.500 | 0.500 | 0.500 | 0.500 |
| dense | html_0.5k | 16384 | knap5.155 | 0.500 | 0.500 | 0.500 | 0.500 |
| hybrid | html_0.5k | 16384 | fp | 0.400 | 0.500 | 0.500 | 0.444 |

## Largest-loss examples (2 per model x arm: FP score - arm score, then longer output)

- **dense knap5.155** `vt|32768|s9109151|0` FP 1.000 (correct, 17 tok, first margin 3.25) vs arm 0.000 (capped, 60 tok, first margin 2.5, mean margin 8.65, tokens with margin<1: 11)
  - gold: `'VMTOL'`
  - FP: `' VMTOL KZFTN ERCPM WPYAM ONRGP'`
  - arm: `' VMTOL KZFTN ERCPM WPYAM ONRGP\n\n**Explanation:**\n\nThe value **32623** is assigned to the variable **VMTOL** in the text. Then, the value is passed through the chain of assignments:\n\n- **KZ'`
- **dense knap5.155** `qa3|16k|2` FP 1.000 (correct, 11 tok, first margin 21.0) vs arm 0.000 (wrong_label, 11 tok, first margin 16.75, mean margin 23.76, tokens with margin<1: 0)
  - gold: `'kitchen'`
  - FP: `'Before the garden the apple was in the kitchen.'`
  - arm: `'Before the garden the apple was in the bathroom.'`
- **hybrid kv4** `mk3|32768|s9109161|0` FP 1.000 (correct, 39 tok, first margin 4.0) vs arm 1.000 (correct, 39 tok, first margin 3.62, mean margin 13.00, tokens with margin<1: 1)
  - gold: `'8a9e5f03-7d72-4928-a994-137c24a6ba0b'`
  - FP: `':\n\n**8a9e5f03-7d72-4928-a994-137c24a6ba0b**'`
  - arm: `':\n\n**8a9e5f03-7d72-4928-a994-137c24a6ba0b**'`
- **hybrid kv4** `mk3|16384|s9109160|0` FP 1.000 (correct, 36 tok, first margin 4.5) vs arm 1.000 (correct, 36 tok, first margin 3.25, mean margin 12.96, tokens with margin<1: 1)
  - gold: `'91f73646-493e-4edd-b40a-c0e21fe2c792'`
  - FP: `':\n\n**91f73646-493e-4edd-b40a-c0e21fe2c792**'`
  - arm: `':\n\n**91f73646-493e-4edd-b40a-c0e21fe2c792**'`
