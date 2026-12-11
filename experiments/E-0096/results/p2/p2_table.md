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

Arms with rows: E90 kv4 (AWQ-only, no rot, HF) (200), p1 kv4 (awqclipstd, no rot, HF) (200), E96 kv4 (awqclipstd, rot, engine) (154). Common items n = 154.

| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF) | 154 | 79.9 | 18.2 | 97.6 (n=126) | 15673 |
| p1 kv4 (awqclipstd, no rot, HF) | 154 | 73.4 | 22.7 | 95.0 (n=119) | 17278 |
| E96 kv4 (awqclipstd, rot, engine) | 154 | 96.8 | 0.0 | 96.8 (n=154) | 11138 |

### Paired contrasts (points, 95% bootstrap CI), n = common items

| contrast | acc | cap rate | tokens |
|---|---|---|---|
| p1 - E90: weights (AWQ-only -> awqclipstd), HF, no rot | -6.5 [-13.6, +0.6] | +4.5 [-2.6, +11.7] | +1605 [+448, +2777] |
| kv4norot - p1: PATH (HF generate -> engine), no rot, same weights | (arm has no rows yet) | | |
| E96 kv4 - kv4norot: ROTATION on the engine | (arm has no rows yet) | | |
| E96 kv4 - p1: path + rotation | +23.4 [+16.9, +29.9] | -22.7 [-29.2, -16.2] | -6141 [-7350, -4956] |

### By level (acc %, n; common items)

| arm | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF) | - | - | 85 (n=59) | 86 (n=43) | 69 (n=52) |
| p1 kv4 (awqclipstd, no rot, HF) | - | - | 78 (n=59) | 67 (n=43) | 73 (n=52) |
| E96 kv4 (awqclipstd, rot, engine) | - | - | 97 (n=59) | 93 (n=43) | 100 (n=52) |

### Failure types (common items)

- E90 kv4 (AWQ-only, no rot, HF): {'correct': 123, 'cap_open_think': 27, 'wrong_answer': 3, 'cap_after_think': 1}
- p1 kv4 (awqclipstd, no rot, HF): {'correct': 113, 'cap_open_think': 31, 'cap_after_think': 4, 'wrong_answer': 6}
- E96 kv4 (awqclipstd, rot, engine): {'correct': 149, 'wrong_answer': 5}

### Arms on all their own rows (not paired; early-finisher bias for unfinished arms)

| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF) | 200 | 65.5 | 32.0 | 97.8 (n=134) | 18800 |
| p1 kv4 (awqclipstd, no rot, HF) | 200 | 59.0 | 38.0 | 95.2 (n=124) | 20301 |
| E96 kv4 (awqclipstd, rot, engine) | 154 | 96.8 | 0.0 | 96.8 (n=154) | 11138 |
