## Main (cap 32,768; capped runs score 0)

| arm | n | acc | finish | closed-think | cap rate | tokens mean / median | ftypes |
|---|---|---|---|---|---|---|---|
| fp | 4 | 0.0 | 0.0 | 0.0 | 100.0 | 64 / 64 | {'cap_open_think': 4} |
| kv4 | 4 | 0.0 | 0.0 | 0.0 | 100.0 | 64 / 64 | {'cap_open_think': 4} |
| kv3 | 4 | 0.0 | 0.0 | 0.0 | 100.0 | 64 / 64 | {'cap_open_think': 4} |
| kv2p | 4 | 0.0 | 0.0 | 0.0 | 100.0 | 64 / 64 | {'cap_open_think': 4} |

## Paired FP - arm (points; bootstrap 95%; Holm-3 interval alpha .05/3 = .0167 in braces; fp-only / arm-only)

| arm | diff [95%] {Holm} | fp-only / arm-only | E-0090 no-rotation row FP - arm | change (this - E-0090) |
|---|---|---|---|---|
| kv4 | +0.0 [+0.0, +0.0] {+0.0, +0.0} | 0 / 0 | +21.5 | -21.5 |
| kv3 | +0.0 [+0.0, +0.0] {+0.0, +0.0} | 0 / 0 | +24.5 | -24.5 |
| kv2p | +0.0 [+0.0, +0.0] {+0.0, +0.0} | 0 / 0 | +38.5 | -38.5 |

## Per level (acc / cap rate / median tokens)

| level | fp | kv4 | kv3 | kv2p |
|---|---|---|---|---|
| Level 3 | 0.0 / 100.0 / 64 (n 1) | 0.0 / 100.0 / 64 (n 1) | 0.0 / 100.0 / 64 (n 1) | 0.0 / 100.0 / 64 (n 1) |
| Level 4 | 0.0 / 100.0 / 64 (n 1) | 0.0 / 100.0 / 64 (n 1) | 0.0 / 100.0 / 64 (n 1) | 0.0 / 100.0 / 64 (n 1) |
| Level 5 | 0.0 / 100.0 / 64 (n 2) | 0.0 / 100.0 / 64 (n 2) | 0.0 / 100.0 / 64 (n 2) | 0.0 / 100.0 / 64 (n 2) |

## Per output-length bin (n / acc)

| bin | fp | kv4 | kv3 | kv2p |
|---|---|---|---|---|
| <4K | 4 / 0.0 | 4 / 0.0 | 4 / 0.0 | 4 / 0.0 |
| 4-8K | 0 / - | 0 / - | 0 / - | 0 / - |
| 8-16K | 0 / - | 0 / - | 0 / - | 0 / - |
| 16-32K | 0 / - | 0 / - | 0 / - | 0 / - |
| cap | 0 / - | 0 / - | 0 / - | 0 / - |

## Measured peak and layout bytes (GiB; state at codec bytes, Q-037)

| arm | B | peak GiB | w4 packed | other weights | KV alloc | state fp32 alloc | state at codec | total at codec | err |
|---|---|---|---|---|---|---|---|---|---|
| fp | 1 | 10.1 | 0.00 | 7.83 | 0.50 | 1.50 | 1.50 | 9.83 | None |
| kv4 | 1 | 5.2 | 1.79 | 1.19 | 0.38 | 1.55 | 1.55 | 4.91 | None |
| kv3 | 1 | 5.1 | 1.79 | 1.19 | 0.31 | 1.55 | 1.55 | 4.85 | None |
| kv2p | 1 | 5.2 | 1.79 | 1.19 | 0.25 | 1.55 | 0.31 | 3.55 | None |
