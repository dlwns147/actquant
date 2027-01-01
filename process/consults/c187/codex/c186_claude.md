**Answer to the PROMPT.md questions (consult c186): scores that are not closeness of outputs**

**(1) Families outside KL / gradient**

| family | quantity | why it could beat KL | on record against it |
|---|---|---|---|
| A. Outcome agreement (RL reward, self-consistency) | R(plan) = P[â_plan = â_uncompressed] over draws | It targets the answer directly. KL weights every token equally. | Its noise is the same as labelled answers (below). The lead's "never run" is right for the search. Steps 396 and 409 were labelled single comparisons. |
| B. Progress to own answer | J = E_{i,t}[log q(a_i \| x_{i,≤t}, close) − log mean_{j≠i} q(a_j \| x_{i,≤t}, close)] | It looks only at answer content, so the form and style tokens that fill KL drop out. | "Never run" is half wrong. The gold-answer form was run: step 6b moved .014 nat, and step 7 showed cost only at 8,192 in a few texts (median 0). Step 1b: after a forced close the answer is still right in 59 of 62, so the answer is often settled early. The own-answer contrastive J was never run. |
| C. Unique information | I(unit; future recall \| all other units), measured by recall slips | KL adds up one unit at a time (first order). Recall does not, so state content that KV duplicates can go. | Partly run. Steps 268 and 273 counted recall slips by distance. Step 274A chose units by recall KL and came out .94 worse than X's. Step 255 left the carrier unshown. State-vs-KV uniqueness was never run. |
| D. Cache theory (reuse distance, Belady) | score = expected time to next use; half life for state heads | It removes what will not be read again. | Steps 219–222: quarters by half life give opposite signs on maths and puzzles (+47 / −32). Killed. |
| E. Control (error growth) | noise × Σ_k ‖A^k‖, i.e. how much the dynamics amplify an injected error | It prices how errors grow, not the one-step effect. | PM-KVQ's range × error is a crude form of it. Step 188 found no useful forgetting at 8 bit, and step 200 showed the derived write rule did not lower read error. |
| F. Ending hazard | hazard of `</think>` | — | Step 6b reads as local stopping; step 264 is noise; the binary KL of `</think>` is about 0. The user's rule does not credit earlier endings anyway. |

**What KL's two failures really are.** Once in 9 writes against every write comes to −7.25 on answers, but only +0.68 [−0.3, 1.8] among texts where both ended. So that failure is about endings, which no allocation score is credited for. The GGA head order row, where D is wrong at 8K + 16K, falls to +2.2 [−1.0, 5.4] on new draws. So the target a new score must beat is itself not firm.

**One more point.** Any smooth score is, to first order, a gradient of *something*. What would make a score new is the functional it measures (the answer instead of every token), not getting away from gradients.

**(2) Pick: B, the own-answer margin J.** It runs on saved texts by replay, with no new generation.
- Nearest published work is [DEER](https://arxiv.org/abs/2504.15895). It uses trial-answer confidence at forced closes to decide when to stop thinking, not to allocate memory. Its follow-ups report that Qwen3 is overconfident at these closes, which is why J uses a contrastive margin rather than the raw probability.
- [R-KV](https://arxiv.org/abs/2505.24133) is the nearest work to family C: a redundancy score for evicting tokens.
- [KVTuner](https://arxiv.org/abs/2502.04420) and similar mixed-precision searches use attention error, gradient or KL. I found no label-free, answer-based scoring of bit widths per unit.
- What is left to us: an answer functional used for state and KV widths, on a hybrid model.

**(3) Noise, by arithmetic**
- **Labelled answers and family A:** −7.25 [−11.8, −2.5] at n = 400 gives SE 2.37, so the sd of a paired right/wrong difference is about 47 points. Telling plans 3 points apart (two-sided 95 %, 80 % power) needs n = (2.8 × 47 / 3)² ≈ 1,950 texts, about 5 cells.
- **Cost of that:** the 98 GPU-h plan covered 36 cells, about 2.7 GPU-h a cell, so about 13 GPU-h per pair of plans. A can be no cheaper, since the uncompressed model's own answer is also a draw. That number rules A out as a search signal over many plans.
- **J:** per-text noise from step 6b is an SE of about .018 nat at n ≈ 150, so sd ≈ .22 nat a text. With the 800 saved texts of a 8K + 16K pair, the SE is about .008 nat. J is continuous and needs no draws, so it can resolve pairs that answers cannot.

**(4) Test.** Replay J on the 11 saved pairs of step 423, closing every 512 tokens, with a_i the text's own final answer.
- **Bar:** J has the answers' sign on the 8 rows where D was right. It also gets the GGA 8K + 16K row right (ours better), with a CI that excludes 0, and the 4K GGA row the other way.
- **Kill:**
  - the GGA 8K + 16K CI covers 0 or has the wrong sign; or
  - J's rank correlation with D across the 11 rows is ≥ .9, which would make it KL again; or
  - J is flat in the way step 6b was (|Δ| < .02 nat on the PM-KVQ @5 row, where answers differ by +7.2).

**(5)** Run J, because it is cheap. Do not run A or a search built on A: about 13 GPU-h per pair of plans to tell 3 points apart.

```
PICK:     B – own-answer contrastive margin J at forced closes (replay, saved texts)
QUANTITY: J = E_i,t [ log q(a_i | x_i,<=t, close) − log mean_{j≠i} q(a_j | x_i,<=t, close) ], closes every 512 tokens
TEST:     step 423's 11 saved pairs (400–800 texts each), same plans, no new draws
BAR:      sign = answers on D's 8 right rows AND GGA 8K+16K row right with CI excluding 0 (4K GGA row opposite)
COST:     1–3 GPU-h plus a replay program (answer search A: ~1,950 texts ≈ 13 GPU-h per pair of plans, not run)
KILL:     GGA 8K+16K CI covers 0 or wrong sign; rank corr(J, D) ≥ .9; |ΔJ| < .02 nat on the PM-KVQ @5 row
```

Sources: [DEER, arXiv 2504.15895](https://arxiv.org/abs/2504.15895); [R-KV, arXiv 2505.24133](https://arxiv.org/abs/2505.24133); [KVTuner, arXiv 2502.04420](https://arxiv.org/abs/2502.04420); [KVmix, arXiv 2506.08018](https://arxiv.org/pdf/2506.08018v3)
