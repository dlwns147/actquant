# p1 (descriptive, not part of the locked verdict). cap 32,768, capped = 0. E-0090 and p1 use the HF generate path (not batch-invariant); E-0096 uses the batch-invariant engine.

| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF) | 200 | 65.5 | 32.0 | 97.8 (n=134) | 18800 |
| p1 kv4 (awqclipstd, no rot, HF) | 200 | 59.0 | 38.0 | 95.2 (n=124) | 20301 |
| E96 kv4 (awqclipstd, rot, batch-inv engine) | 150 | 96.7 | 0.0 | 96.7 (n=150) | 10681 |

## Paired differences, points, 95% bootstrap CI

| contrast | acc | cap rate |
|---|---|---|
| p1 - E90: weights only (AWQ-only -> awqclipstd), no rotation | -6.5 [-12.5, -0.5] (n=200) | +6.0 [+0.0, +12.0] (n=200) |
| E96 - p1: rotation + engine, same weights | +22.7 [+16.0, +29.3] (n=150) | -22.0 [-28.7, -15.3] (n=150) |
| E96 - E90: both | +15.3 [+9.3, +22.0] (n=150) | -16.7 [-22.7, -10.7] (n=150) |

## By level (acc %, n common to nothing: each arm its own items)

| arm | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF) | - | - | 79 (n=67) | 72 (n=54) | 49 (n=79) |
| p1 kv4 (awqclipstd, no rot, HF) | - | - | 72 (n=67) | 57 (n=54) | 49 (n=79) |
| E96 kv4 (awqclipstd, rot, batch-inv engine) | - | - | 97 (n=58) | 93 (n=42) | 100 (n=50) |

## Failure types

- E90 kv4 (AWQ-only, no rot, HF): {'correct': 131, 'cap_open_think': 61, 'wrong_answer': 3, 'cap_after_think': 3, 'stop_open_think': 2}
- p1 kv4 (awqclipstd, no rot, HF): {'correct': 118, 'cap_open_think': 72, 'wrong_answer': 6, 'cap_after_think': 4}
- E96 kv4 (awqclipstd, rot, batch-inv engine): {'correct': 145, 'wrong_answer': 5}
