**A. Does the noise count in 2 hold?**

Yes, for the estimator as it was proposed. By the score-function identity, Cov(F, L_h) is the change in the chance of ending, so the units match. With Var(F) about .25 and sd(L_h) about .45, the error at 400 texts is about .011. Set against .0009 a head, that gives your .08. The count has three soft spots:
- It assumes the .148 is spread evenly over the 162 heads. If a few heads carry most of it, their signal to noise is several times higher.
- Ranking groups (layer by half-life bin, about 20 heads each) raises signal to noise about 4.5 times.
- Most importantly, the codec's effect is not a small zero-mean nudge. It contains a systematic term, a, and a sampling estimator wastes that structure.

**The cause.** The codec shrinks old content by a at every write, and that shrinkage is forgetting. A slow head with a half life of 784 tokens forgets about .09 % a token. At 3 bit, a = .07 % a write, which nearly doubles that head's forgetting. At 2 bit, a = 4.7 %, which brings the half life down to about 14 tokens. So XG is the published "faster decay shortens thinking" effect, added by the codec, with nobody setting it by hand. It is aimed at the slowest heads, which is exactly what W0 picks. This is why X cannot find it:
- X's price is squared, so it is blind to sign.
- It is measured on given text, while the effect lives in what gets written.
- It is always positive, so lowering before memory is full can never win.

**B. Is 3 sound?**

Mostly. The exact form is the performance-difference identity (Kakade and Langford, 2002): the gain equals the sum over steps of the change in next-token chances, weighted by the uncut model's advantage, with states taken from the cut model's own text.
- **Probe bias:** a constant error in V cancels, because the changes in chances sum to zero. Only error that varies across candidate tokens leaks in.
- **Tokens not sampled:** use the top 8 by change in chance. For the closing token V is known exactly.
- **Zero-mean rounding:** its mean effect is second order. The shrinkage a is first order with a known sign.
- **Drift from the given text:** this is the identity's own first-order error, small per write.

The estimator I would use instead is not sampled at all. Give each head a scale on its kept old content. Take one gradient of the probe's predicted chance to end in the memory left, summed over tokens, with respect to all 768 scales together. Head h at width w then scores a_h(w) times its gradient, plus X's second-order noise term for that width.
- **Variance:** across texts only, with no outcome sampling. At 200 texts I expect a standard error of a few percent of the head's own score; you can check this from the spread across texts.
- **Cost:** one forward and backward pass over each 8K text, about 3 times a forward pass. That is roughly 2 to 4 GPU-hours for all heads at all 4 widths. Training the probe on stored free texts and their lengths costs almost nothing.

**C. Why is the gain gone at 16K?**

Forgetting buys shorter texts, and shortness is only worth something to texts that would otherwise run past the deadline. At 16K, fewer of X's texts run past it, while the extra forgetting builds up over twice as many writes and starts to cost answers (puzzles -5). To predict this in advance, the score must contain the deadline: V must be the chance to end within the memory left, not the expected tokens still to write. Its damage term must also grow with the number of writes left. A score of expected remaining tokens would wrongly forecast the gain at every length.

**D. How the score enters the search under the cap**

The one currency is the chance of ending by the deadline. Texts that end are 97 % right, so damage shows up through the 3 % that end but are wrong. For that, use agreement with the uncut model's own answer, which needs no labels. A cut's value can now be positive or negative.

At each moment the plan picks widths to maximise the summed value subject to bytes at most the cap. Solving that by its dual gives a price for a byte: the value of the cheapest cut that the freed byte would delay. So the price comes out of the problem and is never set by hand. Lowering before memory is full is chosen whenever its value is positive, which X can never do.

**E. Nearest published work**

- RLKV ([2510.08525](https://arxiv.org/pdf/2510.08525)) uses reinforcement learning to find which heads matter for reasoning.
- ForesightKV ([2602.03203](https://arxiv.org/html/2602.03203v1)) learns each entry's long-term contribution.
- DYNTS ([2601.18383](https://arxiv.org/pdf/2601.18383)) trains a predictor of which tokens steer the answer.
- Remaining-length probes are in 2607.05316.

None prices the shrinkage of a recurrent-state codec as forgetting, and none sets bit widths by the gradient of a deadline-aware value. Those two pieces would be ours.

**F. Cheapest test that kills it**

1. **From the replays, free.** Train the probe on uncut texts. For each of the 18 arms, take the log-ratio of each given token's chance under the arm versus uncut, weighted by the change in the probe's value at that step, and summed. Rank-correlate that with the measured free-text lengths. It must order XG above XN and predict XF3's gain at 8K but not at 16K. **Kill if** the Spearman on the eight fresh sets is below .6, or either of those signs is wrong.
2. **The test of the cause, one run.** Rerun XG with a corrected the same way b and c already are (rescale kept content by 1/(1+a)). **Kill the shrinkage cause if** this keeps more than half of the +14.8. The 6-bit and fast-head arms you are already running are a free cross-check: fast heads should gain little, and 6 bit should gain less than 3 bit.

**Forecast:** correcting a removes most of the gain, and the replay test passes on maths and is weak on puzzles.

**Would I stop?** If the correction run keeps the gain, yes. I would drop the scoring line and treat the 3-bit start as a fixed plan for each length.

Sources:
- [Which Heads Matter for Reasoning? RL-Guided KV Cache Compression (2510.08525)](https://arxiv.org/pdf/2510.08525)
- [ForesightKV (2602.03203)](https://arxiv.org/html/2602.03203v1)
- [DYNTS (2601.18383)](https://arxiv.org/pdf/2601.18383)
- [Value-Aware Stochastic KV Cache Eviction (2606.03928)](https://arxiv.org/pdf/2606.03928)
