# Accuracy against computed peak bytes with the stop as a variable (review 1225-0345 D2, records only, 2026-12-25)
Bytes = state 7.0 MB + ring 8.4 MB + cached tokens x KV bytes (4,608 at 2 bit, 6,656 at 3 bit; E-0193 plan). COMPUTED, not measured. T counted as the source step counts it; the answer after the stop (box: 64, table: up to 800 tokens) and the prompt inside a generated-token T (steps 65) are not in the bytes. Runs differ in seeds and items: read within a row group.

| Items | Plan, KV | Stop at | Computed peak | Right | Source |
|---|---|---|---|---|---|
| MATH 88, 3 seeds | HX1017, 3 bit | none | 135 MB | 86.4 | E-0193 r24, step 1d |
| | HX1017, 2 bit | none | 98 MB | 67.4 | E-0193 r24 |
| | HX1017, 3 bit | 14,336 | 111 MB | 95.5 | step 1d |
| | HX1017, 2 bit | 14,336 | 81 MB | 92.0 | E-0193 r24 |
| | HX1017, 3 bit | 8,192 | 70 MB | 93.9 | step 1d |
| | HX1017, 3 bit | 4,096 | 43 MB | 92.0 | step 1d |
| | HX1017, 3 bit | 2,048 | 29 MB | 79.2 | step 1d |
| never-used maths 200, 1 seed | HC, 3 bit | none | 135 MB | 30.0 | step 62 |
| | HC, 3 bit | 14,336 | 111 MB | 67.0 | step 64m |
| | HC, 3 bit | 8,192 | 70 MB | 53.5 | step 65 |
| puzzles, 2 to 4 houses, 414, 1 seed | HC, 3 bit | none | 135 MB | 99.3 | step 62 |
| | HC, 3 bit | 4,096 | 43 MB + prompt | 98.3 | step 65 |
| puzzles, 5 to 6 houses, 132, 1 seed | HC, 3 bit | none | 135 MB | 76.5 | step 62 |
| | HC, 3 bit | 4,096 | 43 MB + prompt | 57.6 | step 65 |

Reading. Easy items (MATH 88, small puzzles) need no late tokens: a stop at 4,096 costs a third of the memory and loses nothing (MATH) or a point. Hard items (never-used maths, 5 to 6 houses) gain from tokens: +13.5 from 8,192 to 14,336 and +18.9 from 4,096 to the end. Narrowing over time can earn its place only there. MISSING: hard items with KV 2 bit or narrowed at a stop; KV 4 bit or wider with an early stop; any measured peak. The stop itself is published (s1 2501.19393, 2510.10964).
