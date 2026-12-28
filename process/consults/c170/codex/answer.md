1. ROOT CAUSE

My hypothesis is that X misses both the accumulation of small write errors and the bounded response to large ones. With inputs held fixed, the state error obeys

E_t = α_t E_{t−1}(I − β_t k_t k_tᵀ) + r_t,

where r_t is rounding of the already perturbed write. Its conditional mean need not vanish. Repeated rounding can suppress small updates. The read is E_t q_t, subsequently normalized, gated and projected. Early read errors also change later layers’ keys, gates and writes. Half-life captures none of that downstream amplification. Conversely, normalization and changes in the winning logit can make quadratic extrapolation grossly excessive for a ruined head.

Refutation — replay U, Y and Q at 4 and 2 bits, once rounding only at conversion and once at every write, on 24 common texts (288 rows, 0.66 GPU-hour). Record tokenwise read error and FK by distance from conversion. I predict a growing repeated-write excess at 4 bits, greater logit damage per read-error energy early, and declining FK per squared linear prediction at 2 bits. Absence of these signatures kills this account.

2. METHOD

Learn the marginal cost of changing a write regime **given what is already compressed**. At overflow choose the legal unit and lower width minimizing

[estimated FK(current plan with change) − estimated FK(current plan)] / actual bytes released.

Include direct jumps. Recompute after each cut, using current length and elapsed time since earlier cuts.

Budget 50 batches of 95 rows (10.83 GPU-hours). Per text use one reference, six unchanged controls and 44 paired plans. Draw backgrounds along randomized compression trajectories. In each pair randomly change multiple independently assigned units, balancing widths, layers and KV participation across pairs. Replay actual conversion times and continued writes. Fit paired FK differences by ridge regression with text-held-out regularization. Predictors are counts by layer and width, sums of X and half-life within those cells, KV layer/type/width counts, and their interactions with elapsed writes and background state and KV compression. Use token windows for elapsed time. Estimate all 3,200 alternatives by changing one unit’s predictors. This is pooled estimation, nowhere near enough independent observations for 3,200 unrestricted prices. Controls measure the floor. Validate on withheld whole plans.

L/T gives 2.37× FK and 2.48× RK for twice the heads, roughly extensive. J/Z gives 1.93× FK and 1.19× RK for 15.8× X. Same-head P/Q gives 1.17× and 1.05× for 2× X. Width saturation is compelling. Cross-head interaction remains unproved.

3. NEW

The publishable finding would be that accumulated rounding changes the marginal ordering of recurrent versus KV cuts as the compressed background ages, and exploiting those reversals beats a fixed table of long-replay singleton KL prices at equal bytes.

4. DECISIVE TEST

Use five batches for a pilot fit and three fresh batches for paired evaluation (1.73 GPU-hours total). Freeze X’s state-only byte target at token 2,048. Compare X, the fitted allocator and its interaction-free ablation at identical bytes on common texts. Forecast at least 30 fewer early-layer 2-bit heads and 20% lower mean FK versus X. Kill if FK improves under 10% or its paired 95% interval includes zero. Drop the interaction claim if the ablation ties.

Then freeze all three joint policies and grade paired free answers on fresh puzzles at .50 and .60, reporting accuracy differences and paired intervals.