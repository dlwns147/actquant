## Main (cap 32,768; capped runs score 0)

| arm | n | acc | finish | closed-think | cap rate | tokens mean / median | ftypes |
|---|---|---|---|---|---|---|---|
| fp | 200 | 87.5 | 91.0 | 91.5 | 9.0 | 12858 / 9278 | {'correct': 175, 'wrong_answer': 7, 'cap_open_think': 17, 'cap_after_think': 1} |
| kv4 | 200 | 77.0 | 79.5 | 80.0 | 20.5 | 16079 / 12023 | {'correct': 154, 'wrong_answer': 5, 'cap_open_think': 40, 'cap_after_think': 1} |
| kv3 | 200 | 78.5 | 80.5 | 82.0 | 19.5 | 16539 / 13308 | {'correct': 157, 'wrong_answer': 4, 'cap_open_think': 36, 'cap_after_think': 3} |
| kv2p | 200 | 52.5 | 55.0 | 57.5 | 44.5 | 21236 / 26264 | {'correct': 105, 'wrong_answer': 5, 'stop_open_think': 1, 'cap_after_think': 5, 'cap_open_think': 84} |

## Paired FP - arm (points; bootstrap 95%; Holm-3 interval alpha .05/3 = .0167 in braces; fp-only / arm-only)

| arm | diff [95%] {Holm} | fp-only / arm-only | E-0090 no-rotation row FP - arm | change (this - E-0090) |
|---|---|---|---|---|
| kv4 | +10.5 [+5.0, +16.0] {+3.5, +17.5} | 29 / 8 | +21.5 | -11.0 |
| kv3 | +9.0 [+3.5, +14.5] {+2.5, +16.0} | 26 / 8 | +24.5 | -15.5 |
| kv2p | +35.0 [+27.5, +42.5] {+26.0, +44.5} | 76 / 6 | +38.5 | -3.5 |

## Per level (acc / cap rate / median tokens)

| level | fp | kv4 | kv3 | kv2p |
|---|---|---|---|---|
| Level 3 | 91.0 / 6.0 / 6443 (n 67) | 85.1 / 11.9 / 8450 (n 67) | 85.1 / 11.9 / 7898 (n 67) | 67.2 / 31.3 / 11508 (n 67) |
| Level 4 | 85.2 / 11.1 / 8187 (n 54) | 75.9 / 18.5 / 12178 (n 54) | 75.9 / 20.4 / 13342 (n 54) | 48.1 / 42.6 / 24814 (n 54) |
| Level 5 | 86.1 / 10.1 / 14134 (n 79) | 70.9 / 29.1 / 18396 (n 79) | 74.7 / 25.3 / 18274 (n 79) | 43.0 / 57.0 / 32768 (n 79) |

## Per output-length bin (n / acc)

| bin | fp | kv4 | kv3 | kv2p |
|---|---|---|---|---|
| <4K | 43 / 100.0 | 24 / 100.0 | 22 / 100.0 | 19 / 100.0 |
| 4-8K | 45 / 93.3 | 48 / 95.8 | 49 / 100.0 | 30 / 100.0 |
| 8-16K | 52 / 96.2 | 44 / 93.2 | 39 / 92.3 | 32 / 96.9 |
| 16-32K | 42 / 95.2 | 43 / 100.0 | 51 / 98.0 | 30 / 83.3 |
| cap | 18 / 0.0 | 41 / 0.0 | 39 / 0.0 | 89 / 0.0 |

## Measured peak and layout bytes (GiB; state at codec bytes, Q-037)

| arm | B | peak GiB | w4 packed | other weights | KV alloc | state fp32 alloc | state at codec | total at codec | err |
|---|---|---|---|---|---|---|---|---|---|
| fp | 32 | 43.3 | 0.00 | 7.83 | 33.50 | 1.50 | 1.50 | 42.83 | None |
| kv4 | 160 | 64.4 | 1.79 | 1.19 | 53.44 | 7.73 | 7.73 | 64.16 | None |
| kv3 | 32 | 13.5 | 1.79 | 1.19 | 8.56 | 1.55 | 1.55 | 13.10 | None |
| kv2p | 64 | 19.4 | 1.79 | 1.19 | 12.88 | 3.09 | 0.62 | 16.48 | None |
