# PI position (written before reading answer.md)
No, JSD is not required. Raw teacher-forced JSD should not be the judge: at equal bytes it preferred the plan that scored lower in accuracy, and part of it may be a redraw floor.
1. What the model must predict: the expected loss over redraws, in excess of the fp32-state plan (E J(b,T) - E J(R,T)); the kernel (JSD, KL) matters little at small errors since both are the same quadratic form.
2. Which loss: chosen by validation against accuracy on plans that already have it, not by taste. Candidates: JSD, excess JSD, log loss on the teacher's tokens (signed), frequency of large per-token errors (tail, since one bad step can derail a long answer).
3. Accuracy stays the final judge.
Next: score the candidates on existing plans with known accuracy (retrodiction). Few plans: can reject a score, cannot prove one.
