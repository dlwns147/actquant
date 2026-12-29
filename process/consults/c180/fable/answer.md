**A. Noise count.** It holds. sd(F)·sd(L_h)/√400 ≈ .46 × .45 / 20 = .010 against .0009 gives .09 a head and about 210,000 texts for 2 sigma. It is even kind: with 162 heads the summed L has sd near 5, far outside first order. The estimator is dead.

**B. Is 3 sound.** In form, yes: it is the performance-difference identity. It is exact when the texts are sampled from the cut plan and V belongs to the uncut model; on uncut texts it is first order only.

- **Variance.** Var(F) equals the sum over tokens of the squared one-token advantage A_t = V(t, y_t) − mean_y V(t, y). With the outcome replaced by A_t, variance falls by Var(F) / mean A², which is about T if the advantage is spread evenly and less if a few tokens decide. With T = 9,000, a head goes from .08 to about 7 sigma with an exact V.
- **Probe bias.** Errors in V that depend only on the prefix cancel, because the probability changes sum to zero. Only the dependence on the next token matters, and R² on remaining length does not test that. The unbiased fix (add likelihood-ratio × residual) brings the noise back as 1 − R², so it is useless; you must accept the bias and measure it. Let ρ be the correlation of the probe's advantage with the true advantage from forks; ranking 768 heads needs ρ above about .3.
- **Unsampled tokens.** Use a probe on the pre-token hidden state plus the output embedding of y, so one pass gives all y, summed over the top 16.
- **Zero-mean error.** A gradient score sees only the shrink (−a·M), which is about nil at 3 and 4 bit, where XG and XF4 gain. So the 3-bit effect is the even, second-order part.

Estimator:
- G = Σ_t Σ_y p_t(y) · [Q̂_B(t, y) − V̂_B(t)], with Q̂_B = chance the text ends within the B tokens memory still allows.
- score(h, w) = odd part + even part.
- Odd part: one backward pass of G a text, dotted with the codec's actual error trace, for all heads and widths at once (X's machinery, signed).
- Even part: [G(+e) + G(−e) − 2G(0)] / 2 with the rounding residual sign-flipped, two forward passes a head on a subsample, scaled by the measured noise variance a width.

Cost, my rough guess (your throughput is not in the brief):

| Step | GPU-h |
|---|---|
| Probe | 1 |
| Forks (200 states × 2 tokens × 8 rollouts) | 6 |
| Backward over 400 texts | 5 |
| Even part | 10 |
| Total | about 22 |

**C. Why the gain is gone at 16K.** The gain is not a property of W0. At 16K under cap .50 nothing else is cut before about 8K tokens, and W0 at 3 bit alone gives maths +3, puzzles −5. At 8K XG's early closings (41 against 13) escape two things that bind there: the deadline, and the other cuts that start near 4K. At 16K neither binds for those texts; the remaining maths failures never end, and only 2 bit ends them. This is my reading, not a tested fact.

To say this in advance the score must take the budget as argument (an ending-time distribution, not a scalar V) and be computed under the plan's own future cuts. A fixed additive price a head cannot.

**D. Search.** One currency: V_B, the chance to end right within the budget.
- Bytes enter only through B: freed bytes ÷ the plan's bytes a token = tokens gained, worth ∂V/∂B, the density of ending times at the boundary (zero when the deadline is slack).
- Lower unit u at token t when score(u, w, t) + ∂V/∂B × tokens gained > 0; take the largest.
- Prices can be negative, so cuts before memory is full become possible.
- Refit V on texts of the current plan after each step.

**E. Nearest work** (from memory, not searched; I could not verify your two arXiv numbers).
- Performance-difference lemma: Kakade and Langford 2002.
- All-action policy gradients: Ciosek and Whiteson 2018.
- Remaining-length prediction for scheduling: Zheng 2023; Shahout 2024 (TRAIL).
- Prefix value functions steering decoding: Mudgal 2023.
- Bit widths set by reinforcement learning on final accuracy: HAQ 2019.

Ours would be a budget-indexed value of the text used as a signed price of memory precision, with the byte exchange rate equal to the ending density.

**F. Cheapest kill.**
1. Fit the probe on recorded free texts.
2. Score the ten arms and eight fresh sets against measured finish rates, using the sampled-token form on recorded log-probs: Σ_t (p_cut/p_uncut − 1) · Â_t.

Kill if any of:
- Spearman below .8 on the eight fresh sets.
- XG not above XN on maths.
- The W0-3-bit score at 16K not within a third of its 8K value's size around zero.
- Fork ρ below .3.

Forecast: 35 % it passes; the fork ρ is the likely failure.

I would not bet the line on ranking single heads. In parallel I would search few-parameter plans (width by half-life band, onset time, KV share) directly on free text. I would use shared sampling noise between arms and V̂ as a martingale control variate, which is unbiased for any probe and cuts the 3-point error. If the kill test fails, that becomes the method.
