## 1. Why HX1017 wins

**My ranking is (a) > (d) > (b) > (c).**

HX1017 likely gets useful forgetting in heads that delay closing while preserving writes needed to make progress. Its lead survives removing rounding noise at 13.2 points [9.2, 17.8], versus 11.0 in the codec.

- **(a) Weak writes change generation.** W5S gained 14 points from compensation. LC9 used 800 more tokens than LH, consistent with slower progress, though fewer closes alone can explain longer generations.
- **(d) Gradients miss large changes or interactions even on fixed text.** Weak writes drove 86% of A9’s predicted 5.2-point advantage. It got 1.2 [−2.2, 4.5] and zero advantage in correct answers.
- **(b) Forgetting does not add.** C9 beat D9 by 4.0 [0.5, 7.5] against 5.8 predicted. Forgetting placement matters. Additivity remains open.
- **(c) Borrowed law.** It undershot real C9 by 5 points and W5S by 14. It could exaggerate the gap, but the real gap persists.

## 2. Run step 19

Only LC9a is missing. Bootstrap the forgetting-only gap and its remainder from 13.2 jointly by prompt. Your 5.5–7 thresholds overlap. Report both contributions, recognizing that this decomposition assigns interactions to writes.

**Cheaper separator for (a) versus (d).** Replay both full laws on step 9’s exact texts and sum closing probabilities. A large gap already there implicates the gradient approximation. If small, cross-read existing LH and LC9 generations as in step 12 to measure the text contribution.

Run step 20 too, but step 16’s HX−D0 interval [−1.1, 12.5] cannot establish that the deficit arises earlier.

## 3. Solution

**Set forgetting independently by head, compensate weak writes, then allocate bits where compensation leaves residual damage.**

The smallest decisive test is one new real-codec arm, C9 with W5S compensation at unchanged widths. Verify forgetting stayed fixed. Pair 200 prompts × two seeds against existing C9 and HX1017. Require the confidence interval for correct answers per attempt against HX1017 to clear zero. Track closing separately.

Nearest work is [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) on stalled decay and [Preserving Updates](https://arxiv.org/abs/2610.15709) on protecting write direction without extra storage. Your opportunity is deliberately controlling both at equal bytes.