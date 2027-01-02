# Facts for round i56 (measured or read in the papers; no reading of ours)
USER, newest (2027-01-02 15:57): "그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아"
Three literature surveys written today, whole: experiments/E-0194/survey/s1_control.md, s2_statecode.md, s3_failure.md. Their claims rest on the pages they say were opened; snippets prove nothing.
## Findings of other works that bear on our record
- 2612.11997 (long reasoning, compressed weights): acc_Q(B) = alpha acc_D(B / kappa); alpha = collapse, kappa = budget dilation. Teacher-forced KL / TV ranks alpha (Spearman .93 to .94), not kappa in mild regimes (|rho| <= .58). No recurrent state, no memory limit that the output itself fills.
- 2611.12127: a BF16 nearest-rounded state lengthens reasoning in five of six hybrids; teacher-forced KL mis-ranks state-head groups: the slowest octile holds 49 % of KL and repairing it changes nothing, heads of middle decay carry the effect (one model; did not transfer to two others).
- 2608.04771: KV eviction at 25 % lengthens answers by 39 % and 79 % (two models). 2611.40077: faster decay shortens thinking by 12 to 23 %.
- 2610.24955 MemPrice: one-way precision levels of agent memory under a price on occupancy; assumes demand does not depend on the choice.
- 2611.06084 SEED, 2612.27979 ReBasis, 2612.02307 Plane, 2611.14246 SinkState: low-rank or sink + residual state; none lets width or rank fall by a memory limit during one text.
- 2607.09800: counting lost updates did not choose the better training precision.
## Our record, state write rules, Qwen3.5-4B (W1 every write; W9 once in 9; R1 rolling)
Replay of 24 texts at one FIXED width (step 431), slow tenth of heads. loss = share of the written content missing in the stored state; read error relative to W1:
| bit | loss W1 / W9 / R1 | read error W9 / R1 over W1 |
|---|---|---|
| 8 | .139 / .090 / .274 | .21 / 1.28 |
| 6 | .426 / .466 / .757 | .68 / 2.04 |
| 4 | .947 / 1.074 / 1.219 | 1.10 / 1.66 |
| 3 | 1.086 / 1.303 / 1.374 | 1.04 / 1.20 |
| 2 | 1.205 / 1.413 / 1.466 | .93 / 1.02 |
The joint fit behind `loss` explains little (R2 .01 to .44). All heads at 3 and 2 bit: W1 and R1 hold texts that run away (read error 1e11 and more).
Answers: nothing lowered (8 bit) W9 - W1 -3.1 [-7.5, 1.1], R1 -17.4 against exact, W1 level with exact; falling widths at .50 W9 - W1 -7.0 [-10.5, -3.5], of which 5.75 stand before the first 3-bit cut. Of 77 slow heads 72 stand at 8 bit up to token 6,656, none at 4 bit before 9,984.
The method with its state left at 8 bit against falling: -2.5 [-5.5, 0.5], -0.5 [-3.4, 2.2], counters -0.25 lines: W1's large losses at low width cost nothing measured.
Step 436 (signed read error summed over L tokens), texts read so far: W9 / W1 at L = 4,096 .07 to .09, R1 / W1 .76 to 1.10: does not order the rules as answers do. Last quarter of the texts still runs.
## Our record, length and memory
At .50 28 to 43 % of texts do not end inside the limit; at that token all KV and 617 to 674 of 768 state heads are at 2 bit in every plan that reaches it. Among texts both end, plans differ by about 1 point.
KV never cut - method: 8K -1.25 [-5.0, 2.5]; KOR +2.16 [-0.96, 5.5], ended +2.6 [-0.5, 5.8]. Counters (length set by the task): KV never cut +2.0 [0.6, 3.4] lines.
Free generations on file with the same prompts and seeds up to the first cut: nothing lowered, KV only, state only (step 434, running), both; W1, W9, R1, exact.
Lowering one unit only when the next token does not fit: +2.7, +4.3 counter lines. Which unit first: no shown effect.
## What the surveys propose, and what is on file for it
| proposal | on file |
|---|---|
| share of the written increment that survives, as a score | table above |
| price summed over later tokens | our stored-path price sums over 2,048 later tokens; as head order it earned no answers (383, 398); 2612.27765: same KV allocation at every horizon |
| tail of log p_ref on own text | mean of it on own text chose W9 (423); the tail was not read |
| value-mean direction taken out of the dense code | one value channel holds half the energy; the codec has a scale per column; further scale fits .80 [.61, 1.04] of KL (410, 412) |
| waiting writes at 8 bit | already 264 B a write (128 + 128 values), i.e. 8 bit |
| KV stepped down at low-entropy moments | never run |
| tokens that an action ADDS, in the price | never run; user 12-29: ending sooner is not credited unless general over long outputs; question 11 (may a length term enter the score) is unanswered |
LIMITS: KV 2 3 4, state 2 3 4 6 8 + PW, caps .50 .60, tasks as set; units single heads; no right / wrong labels; no widening; no room measurements; no token positions. About 75 GPU-h left.
