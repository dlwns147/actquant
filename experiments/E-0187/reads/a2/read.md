**Prioritize preserving the reasoning trajectory under quantization, especially on long generations.** The frozen verdict is **Q9_ADDS_CAPS**. Exact state substantially outperforms both quantized arms. HX’s higher closing hazard compensates for some of the damage, but still leaves considerable headroom.

| Arm | Caps | Accuracy | Finished wrong |
|---|---:|---:|---:|
| EE | 47/634 (7.41%) | 92.43% | 1 |
| HX | 92/634 (14.51%) | 83.75% | 11 |
| Q9 | 113/634 (17.82%) | 82.02% | 1 |

Paired bootstrap 95% intervals for excess caps over EE are **Q9 +10.41 pp [8.04, 12.93]** and HX +7.10 pp [4.89, 9.31]. Q9’s entire accuracy deficit against EE comes from caps.

Q9 capped on 70 EE successes, with four reverse cases. MATH contributes 19 versus 3 (+18.18 pp), Zebra 51 versus 1 (+9.16 pp). HX solves 31 of those 70, caps on 35 and finishes wrong on four.

**Exploratory split by EE’s successful generation length**

| EE tokens | Q9 caps / EE successes |
|---|---:|
| ≤2,048 | 0/88 |
| 2,049–4,096 | 1/157 |
| 4,097–8,192 | 16/243 |
| >8,192 | 53/98 |

The effect concentrates on long solutions, yet 17 losses have at least half the budget available at EE completion. Across all items, 253 Q9 generations remain unfinished at 8,192 tokens versus 146 EE. The divergence is already substantial halfway through.

Of the 70 losses, 62 never emit `</think>`. On `s2m304898`, EE finishes correctly in 2,531 tokens while Q9 repeatedly states the correct boxed 4 and announces it will answer. On `s2fz187289`, EE finishes in 4,548 while Q9 is still checking JSON formatting at the cap. Conversely, `s2m305498` shows Q9 still exploring arithmetic alternatives. Both redundant verification and unresolved reasoning occur.

The strongest rival is a distributed delay in committing to an answer. Length dependence alone cannot establish accumulated state corruption. Test whether exact-state intervention on Q9’s own unfinished prefixes restores useful completion before choosing a head group or adding closing pressure.

```
answer: Q9_ADDS_CAPS. Q9 113 vs EE 47 caps, +10.41 pp [8.04,12.93]; HX 92. EE gains 66 correct over Q9.
from: out/ex/ex_0[0-7].jsonl matched to out/s2 and results/pu_{HX,Q9}_*.jsonl by item, prompt, seed and cap. Independently graded EE in memory. (19−3 + 51−1)/634; paired bootstrap 10,000, rng 0.
rival: Delayed commitment versus accumulated reasoning drift remains unresolved. Free trajectories diverge.
next: Replay Q9 prefixes at 4k and 8k with exact state, then compare paired free continuations against Q9, including successful controls. Early-only rescue favors preventive state protection; late rescue favors adaptive restoration; neither favors investigating earlier divergence. Require correct completions, since HX also adds finished errors.
```