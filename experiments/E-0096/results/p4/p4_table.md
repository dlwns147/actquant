# p4 (descriptive, not part of the locked verdict). cap 32,768.

Arms with rows: E90 kv4 (AWQ-only, no rot, HF, PACE48) (200), p1 kv4 (awqclipstd, no rot, HF, PACE48) (200), p2 kv4norot (engine, fp32 state) (200), p4 kv4norot_pace (engine, PACE48 state) (200), E96 kv4 (engine, rot, fp32 state) (200). Items finished in every arm: n = 200.

| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF, PACE48) | 200 | 65.5 | 32.0 | 97.8 (n=134) | 18800 |
| p1 kv4 (awqclipstd, no rot, HF, PACE48) | 200 | 59.0 | 38.0 | 95.2 (n=124) | 20301 |
| p2 kv4norot (engine, fp32 state) | 200 | 78.5 | 18.5 | 96.3 (n=163) | 16370 |
| p4 kv4norot_pace (engine, PACE48 state) | 200 | 59.5 | 37.5 | 96.7 (n=123) | 20093 |
| E96 kv4 (engine, rot, fp32 state) | 200 | 77.0 | 20.5 | 96.9 (n=159) | 16079 |

### Contrasts, each on the items finished in BOTH arms of the pair

| contrast | n | acc | cap rate | tokens |
|---|---|---|---|---|
| STATE codec (engine): kv4norot_pace - kv4norot | 200 | -19.0 [-25.5, -12.5] | +19.0 [+12.5, +25.5] | +3723 [+2529, +4910] |
| PATH at PACE48 state: kv4norot_pace - p1 | 200 | +0.5 [-5.5, +6.5] | -0.5 [-6.0, +5.5] | -208 [-1086, +731] |
| (p2 table) PATH incl. state: kv4norot - p1 | 200 | +19.5 [+13.5, +26.0] | -19.5 [-26.0, -13.5] | -3931 [-5051, -2766] |
| kv4norot_pace - E96 kv4 (state + rotation) | 200 | -17.5 [-24.0, -11.5] | +17.0 [+10.5, +23.5] | +4015 [+2855, +5171] |

### Contrasts on the common set (n = 200)

| contrast | acc | cap rate | tokens |
|---|---|---|---|
| STATE codec (engine): kv4norot_pace - kv4norot | -19.0 [-25.5, -12.5] | +19.0 [+12.5, +25.5] | +3723 [+2565, +4902] |
| PATH at PACE48 state: kv4norot_pace - p1 | +0.5 [-5.5, +6.5] | -0.5 [-6.5, +5.0] | -208 [-1123, +692] |
| (p2 table) PATH incl. state: kv4norot - p1 | +19.5 [+13.0, +26.0] | -19.5 [-25.5, -13.5] | -3931 [-5078, -2760] |
| kv4norot_pace - E96 kv4 (state + rotation) | -17.5 [-24.0, -11.0] | +17.0 [+10.5, +23.5] | +4015 [+2829, +5205] |

### By level (acc %, n; common items)

| arm | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF, PACE48) | - | - | 79 (n=67) | 72 (n=54) | 49 (n=79) |
| p1 kv4 (awqclipstd, no rot, HF, PACE48) | - | - | 72 (n=67) | 57 (n=54) | 49 (n=79) |
| p2 kv4norot (engine, fp32 state) | - | - | 82 (n=67) | 81 (n=54) | 73 (n=79) |
| p4 kv4norot_pace (engine, PACE48 state) | - | - | 75 (n=67) | 56 (n=54) | 49 (n=79) |
| E96 kv4 (engine, rot, fp32 state) | - | - | 85 (n=67) | 76 (n=54) | 71 (n=79) |

### By subject (acc %, n; common items)

| arm | algebra | counting_and_probability | geometry | intermediate_algebra | number_theory | prealgebra | precalculus |
|---|---|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF, PACE48) | 79 (n=47) | 62 (n=21) | 75 (n=20) | 42 (n=38) | 50 (n=22) | 89 (n=35) | 47 (n=17) |
| p1 kv4 (awqclipstd, no rot, HF, PACE48) | 85 (n=47) | 43 (n=21) | 65 (n=20) | 24 (n=38) | 55 (n=22) | 89 (n=35) | 24 (n=17) |
| p2 kv4norot (engine, fp32 state) | 91 (n=47) | 81 (n=21) | 80 (n=20) | 61 (n=38) | 82 (n=22) | 86 (n=35) | 59 (n=17) |
| p4 kv4norot_pace (engine, PACE48 state) | 83 (n=47) | 57 (n=21) | 50 (n=20) | 32 (n=38) | 55 (n=22) | 83 (n=35) | 29 (n=17) |
| E96 kv4 (engine, rot, fp32 state) | 91 (n=47) | 86 (n=21) | 85 (n=20) | 58 (n=38) | 82 (n=22) | 80 (n=35) | 47 (n=17) |

### Failure types (common items)

- E90 kv4 (AWQ-only, no rot, HF, PACE48): {'correct': 131, 'cap_open_think': 61, 'cap_after_think': 3, 'stop_open_think': 2, 'wrong_answer': 3}
- p1 kv4 (awqclipstd, no rot, HF, PACE48): {'correct': 118, 'cap_open_think': 72, 'cap_after_think': 4, 'wrong_answer': 6}
- p2 kv4norot (engine, fp32 state): {'correct': 157, 'wrong_answer': 6, 'cap_open_think': 37}
- p4 kv4norot_pace (engine, PACE48 state): {'correct': 119, 'cap_open_think': 73, 'wrong_answer': 4, 'cap_after_think': 2, 'stop_open_think': 1, 'no_boxed': 1}
- E96 kv4 (engine, rot, fp32 state): {'cap_open_think': 40, 'correct': 154, 'wrong_answer': 5, 'cap_after_think': 1}

First differing generated token, kv4norot_pace vs kv4norot (n = 200): median 40, 10% 1, 90% 112

### Arms on all their own rows (not paired; early-finisher bias for unfinished arms)

| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |
|---|---|---|---|---|---|
| E90 kv4 (AWQ-only, no rot, HF, PACE48) | 200 | 65.5 | 32.0 | 97.8 (n=134) | 18800 |
| p1 kv4 (awqclipstd, no rot, HF, PACE48) | 200 | 59.0 | 38.0 | 95.2 (n=124) | 20301 |
| p2 kv4norot (engine, fp32 state) | 200 | 78.5 | 18.5 | 96.3 (n=163) | 16370 |
| p4 kv4norot_pace (engine, PACE48 state) | 200 | 59.5 | 37.5 | 96.7 (n=123) | 20093 |
| E96 kv4 (engine, rot, fp32 state) | 200 | 77.0 | 20.5 | 96.9 (n=159) | 16079 |
