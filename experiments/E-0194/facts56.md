# Facts for round i57 (measured or on file; no reading of ours)
USER, standing (2027-01-02 15:57): "그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아"
Since round i56: surveys s1 to s4 (experiments/E-0194/survey/*.md); step 436 DEAD (signed read error over time, W9 / W1 .085 where above 1 was needed); step 437 STOP (after the first full grid the rate of re-checking is equal, -0.15 [-1.37, 1.10] a 1,000 tokens; failures with a grid +5.28 [1.83, 8.94], without +0.92 [-2.29, 4.13]). The W9 - W1 reversal is no fault of the replay: with the engine's own recorded log-probs W9 is nearer to the uncoded model too (step 423, -2.05 m nats a token).
## Every effect on CONTENT on file (counters: length set by the task; lines right of 100; bar 1.9). Endings on maths, puzzles, KOR are left out: the user does not credit them
| change | Qwen3.5-4B | Falcon-H1R-7B |
|---|---|---|
| KV units one at a time when the next token does not fit, against two lots at fixed tokens, same order and steps | +2.7 [1.1, 4.3] | +4.3 [3.5, 5.1] |
| which units, how deep (our KV price against PM-KVQ's layer order) | -0.2 [-1.4, 1.0] | +0.9 [-0.1, 2.0]; +1.2 [0.4, 1.9] |
| state-head order, ours against GGA+PW | 45.4 / 45.6 | -0.9 [-1.8, -0.1] |
| KV price x .25, x 4 against the state | +0.4, +0.9, not shown | not run |
| state falling against fixed 5 / 4 bit, KV on demand in both | +0.1 [-2.0, 2.3] | +0.1 [-2.2, 2.4] |
| state left at 8 bit against falling | -0.25 [-1.3, 0.8] | not run |
| KV never cut against the method | +2.0 [0.6, 3.4] | not run |
| nothing lowered against the method | +1.0 [-0.2, 2.3] | +0.7 [-0.5, 1.9] |
| 8-bit state: exact against coded at every write, nothing lowered | once in 9 gives +3.5 [1.8, 5.3]; then +0.7 left | +3.1 [1.0, 5.7] |
| stochastic rounding of the 8-bit state (published) | KL 1.6 x worse at 8 bit, 24 x at 4 | +1.6 [0.2, 2.9] |
| exact state INSIDE the method against stochastic | - | step 435, ends about 16:45 |
## Proposals answered on file since the surveys
KV price by read margin or read distance: needs the KV order or the KV / state exchange to matter on counters; x 16 in the exchange and another order move nothing there. Quasi-random (Weyl) rounding in time: read error 2.3 to 3 x nearest at 3 and 4 bit (step 200). Error carry without stored bytes: dropped (410). Rounding chosen a head by the stored-path price: 1.054 x on Falcon, nearest everywhere on Qwen. Extra column scales: .80 [.61, 1.04] of KL.
## What published rivals do about WHEN
PM-KVQ lowers all of a step at fixed tokens; 2611.38968 fixes widths before the run; Downshift 2612.18060 lowers KV when an allocation fails, KV only; ARKV, MemPrice act on tokens or items.
LIMITS: as in facts55.md. About 75 GPU-h left.
