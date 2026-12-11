# p2 (descriptive, not part of the locked verdict). cap 32,768.

## A. fp: E-0096 engine vs E-0090 HF generate (all items each arm has; contrasts on common items)

| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |
|---|---|---|---|---|---|
| E90 fp (HF) | 200 | 87.0 | 9.5 | 96.1 (n=181) | 12522 |
| E96 fp (engine) | 200 | 87.5 | 9.0 | 96.2 (n=182) | 12858 |

Paired E96 fp - E90 fp, n = 200 common items (95% bootstrap CI):

- acc (points): +0.5 [-3.5, +5.0]
- cap rate (points): -0.5 [-4.5, +3.5]
- mean tokens: +336 [-484, +1167]
- identical full sequences: 1 / 200; first differing token position: median 198, 10% 37, 90% 604
- items where the correctness differs: 19 (E96 right & E90 wrong: 10, E96 wrong & E90 right: 9)

## B. kv4 family on items finished in every arm that has rows

Arms with rows: E90 kv4 (AWQ-only, no rot, HF) (200), p1 kv4 (awqclipstd, no rot, HF) (200), p2 kv4norot (awqclipstd, no rot, engine) (200), E96 kv4 (awqclipstd, rot, engine) (200). Common items n = 200.

| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF) | 200 | 65.5 | 32.0 | 97.8 (n=134) | 18800 |
| p1 kv4 (awqclipstd, no rot, HF) | 200 | 59.0 | 38.0 | 95.2 (n=124) | 20301 |
| p2 kv4norot (awqclipstd, no rot, engine) | 200 | 78.5 | 18.5 | 96.3 (n=163) | 16370 |
| E96 kv4 (awqclipstd, rot, engine) | 200 | 77.0 | 20.5 | 96.9 (n=159) | 16079 |

### Paired contrasts (points, 95% bootstrap CI), n = common items

| contrast | acc | cap rate | tokens |
|---|---|---|---|
| p1 - E90: weights (AWQ-only -> awqclipstd), HF, no rot | -6.5 [-12.5, -0.5] | +6.0 [+0.0, +12.0] | +1502 [+585, +2454] |
| kv4norot - p1: PATH (HF generate -> engine), no rot, same weights | +19.5 [+13.5, +26.0] | -19.5 [-26.0, -13.5] | -3931 [-5051, -2766] |
| E96 kv4 - kv4norot: ROTATION on the engine | -1.5 [-6.5, +3.5] | +2.0 [-3.0, +7.0] | -291 [-1376, +743] |
| E96 kv4 - p1: path + rotation | +18.0 [+12.0, +24.0] | -17.5 [-23.5, -12.0] | -4223 [-5359, -3072] |

### By level (acc %, n; common items)

| arm | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF) | - | - | 79 (n=67) | 72 (n=54) | 49 (n=79) |
| p1 kv4 (awqclipstd, no rot, HF) | - | - | 72 (n=67) | 57 (n=54) | 49 (n=79) |
| p2 kv4norot (awqclipstd, no rot, engine) | - | - | 82 (n=67) | 81 (n=54) | 73 (n=79) |
| E96 kv4 (awqclipstd, rot, engine) | - | - | 85 (n=67) | 76 (n=54) | 71 (n=79) |

### Failure types (common items)

- E90 kv4 (AWQ-only, no rot, HF): {'correct': 131, 'cap_open_think': 61, 'cap_after_think': 3, 'stop_open_think': 2, 'wrong_answer': 3}
- p1 kv4 (awqclipstd, no rot, HF): {'correct': 118, 'cap_open_think': 72, 'cap_after_think': 4, 'wrong_answer': 6}
- p2 kv4norot (awqclipstd, no rot, engine): {'correct': 157, 'wrong_answer': 6, 'cap_open_think': 37}
- E96 kv4 (awqclipstd, rot, engine): {'cap_open_think': 40, 'correct': 154, 'wrong_answer': 5, 'cap_after_think': 1}

### Arms on all their own rows (not paired; early-finisher bias for unfinished arms)

| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF) | 200 | 65.5 | 32.0 | 97.8 (n=134) | 18800 |
| p1 kv4 (awqclipstd, no rot, HF) | 200 | 59.0 | 38.0 | 95.2 (n=124) | 20301 |
| p2 kv4norot (awqclipstd, no rot, engine) | 200 | 78.5 | 18.5 | 96.3 (n=163) | 16370 |
| E96 kv4 (awqclipstd, rot, engine) | 200 | 77.0 | 20.5 | 96.9 (n=159) | 16079 |
