**Pursue the trajectory explanation first, while retaining a targeted closing-aware test.** HX1017+quad has a clear upward closing bias relative to EX. Q9 also suppresses some genuine closing opportunities. The aggregate comparison conceals that second mechanism.

### What the paired records show

Mean differences in log probability of `</think>`, with 95% item-bootstrap intervals:

| Setting | Q9 − EX | HX − EX |
|---|---:|---:|
| HX close, 36 Q9-only caps | −0.077 [−0.294, 0.125] | +0.505 [0.232, 0.800] |
| Q9 close, 16 HX-only caps | −0.172 [−0.371, −0.0002] | +0.263 [0.118, 0.411] |
| Q9 capped texts, 31 without closure, log integrated hazard | +0.097 [−0.236, 0.410] | +0.953 [0.616, 1.284] |

The mirror matters because Q9 generated those closing tokens, yet HX still assigns them higher probability. The primary Q9−HX deficit survives the both-closed selection correction at −0.369 [−0.712, −0.059].

**Exploratory split by opportunity.** Among the 31 never-closing Q9 texts, 16 never reach even 1% EX closing probability. Their mean summed probabilities are EX 0.0024, Q9 0.0038, HX 0.0081. These negligible probabilities contribute strongly to the average log ratio.

On the other 15 texts, Q9−EX log integrated hazard is −0.594 [−0.991, −0.217]. At Zebra 187409, position 15,235, EX assigns 34.8%, Q9 2.3%, HX 26.8%. The deficit survives selecting positions where **any** arm reaches 10%, reducing EX-selection bias.

Timing also implicates trajectory. Of 38 positions reaching 10% EX probability on never-closing Q9 texts, 35 occur after the paired HX close. Six additional Q9 caps emitted `</think>` but exhausted the answer budget.

The intervention supports a specific local mechanism. Restoring wider heads raises candidate log probability by 1.319 [0.915, 1.765], while restoring 2-bit heads lowers it by 0.319. This measures state replacement, including exact inputs.

I also found partial free EX records, outside the five requested runs. Across the 244 available matched prompts and seeds, EX capped 23 times, HX 44 and Q9 54. This preliminary comparison favors additional trajectory error. The remaining 390 items were unavailable at inspection. Forced probabilities are raw softmax values, and EX starts from the shared stored prompt state.

```text
answer: HX excess dominates at observed closes (+0.505 vs Q9 −0.077 nats relative to EX), but Q9 suppresses closing on opportunity-bearing capped texts (−0.594 log hazard).
from: out/s4/s4a_0[012], s4b_0[01] JSONL+NPZ, paired column 1 at c−1 and log sums before closure. 37 Q9-only caps = 6 late closes + 16 without EX≥1% + 15 with opportunities. Partial out/ex/ex_{02,05,07} paired against out/s2.
rival: Generator and failure selection can magnify local suppression. Near-zero aggregate log hazard difference does not establish Q9 equivalence.
next: Complete the 634-item free EX pairing. If Q9 caps significantly more than EX, prioritize trajectory diagnostics and wider-head restoration. If Q9 tracks EX and HX caps less, prioritize HX’s early-closing bias. Otherwise retain both mechanisms as unresolved.
```