# E-0191 (lab investigation)
- Question: From an identical prefix, does recurrent-state quantization error change long reasoning by shifting the probability of closing the thinking (h) or by changing what is written instead (r), and is the effect signed (reverses with the error's sign)?
- Goal line: G-80: best state mixed precision with an own, benchmark-free cost model
- Budget: 12 GPU-h
- Opened: 2026-12-23 11:01

## Notebook
- 2026-12-23 11:02 Step 0 (saved replays, no GPU): on identical text every plan raises p(</think>) over exact, HX1017 most (closes per 1,000 tokens 0.172 vs 0.095 exact, 0.121 DB7), and DB7 alone raises entropy. First direct sign of a stop bias on matched prefixes. NEXT: read prior/k1; build the two-process h / r swap (agent), smoke, run.
- 2026-12-23 11:06 Prior k1 read (PARTLY): identical-prefix p(</think>) shift already published for bf16 (2612.29580, opposite sign to ours); plan.md and map.jsonl updated. User asked if stopping is most of the accuracy loss and if that is task-specific. E-0190/code/share190.py (post hoc, seed 1, 634 items): of items exact solves and the arm misses, at the cap: GGA+PW 409/426, W5S 76/81, DB7+RSR 52/70, HX+RSR 20/31, HG7+RSR 21/57. A cap hit is a symptom: on Zebra only 25 of 68 HX caps had the right grid earlier (E-0187 6a). Literature: RTAQ 19-71 % of lost items non-terminated (LiveCodeBench, GPQA, AIME), little on Nemotron-3-Nano; 2611.12127: 128K budget halves the gap only. NEXT: driver smoke for step 1.
- 2026-12-23 11:16 Partner p1 read whole, all three points taken before output: primary = first </think> by the cap; test = paired h effect - r effect; fallback paths counted and bounded; key guard to be added to score191.py. Driver reviewed by me: law and exchange agree with the sampler. Launch smoke.
- 2026-12-23 11:16 run E-0191-r1 started (1 GPU x 0.4 h, code a5ba5bdcbc1b8092): smoke of the h/r swap driver, 16 rows x 256 tokens
- 2026-12-23 11:19 run E-0191-r2 started (1 GPU x 2 h, code 0750f0bfbd2a719d): h/r swap m0_0 m1_0 self (100 rows per job, cap 16,384)
- 2026-12-23 11:19 run E-0191-r3 started (1 GPU x 1.5 h, code 0750f0bfbd2a719d): h/r swap m0_1 m1_1 (100 rows per job, cap 16,384)
- 2026-12-23 11:19 run E-0191-r4 started (1 GPU x 1.5 h, code 0750f0bfbd2a719d): h/r swap m0_2 m1_2 (100 rows per job, cap 16,384)
- 2026-12-23 11:19 run E-0191-r5 started (1 GPU x 1.5 h, code 0750f0bfbd2a719d): h/r swap m0_3 m1_3 (100 rows per job, cap 16,384)
- 2026-12-23 11:19 r1 smoke PASS (RTX PRO 6000: both engines on one GPU, 14.7 GiB each at 16 rows, histories identical, graph captured). score191.py recovers a known answer on fake swap data (h effect = whole gap, r = 0). keys191.py added (guard). r2-r5 launched: 8 cells + self-mix. NEXT: score191.py + keys191.py when all four end.
- 2026-12-23 11:20 Partner p2 read whole, both points taken before any swap output: fallback bounds now use opposite assignments per cell (my first version moved HD - DH by zero); key guard on all CLOSED structured rows, stopped-only beside it. r1 = smoke, already logged PASS; r70 logged in E-0190.
