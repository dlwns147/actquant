**My bet is that HX1017 gets two things right by accident.** It puts forgetting where it helps reasoning finish, while spending enough bits elsewhere to preserve useful information. The cure makes the second job easier. We have evidence for the first job and still need to establish the second.

### 1. The smallest honest test

Build one new plan, F, before looking at any further accuracy.

- Replay five uniform maps (2, 3, 4, 6, 8 bits). Fit the cure independently for every head and width. Replay cured maps to measure the resulting \(a,b,c\) and rounding residual. Ten replays cost about 3 GPU-hours.
- Compute \(E_{hw}\), the predicted change in closing probability from the **post-cure forgetting** of head \(h\) at width \(w\), using gradients on independent calibration texts. Compute standing rounding noise \(N_{hw}\) from residual variance and memory lifetime, as in `mk194t.py`, using FP16 calibration for the reference lifetime.
- Maximize \(\sum_h E_{h,w_h}\), subject to exactly 7 MB including codec overhead and \(\sum_h N_{h,w_h}\) no greater than that of a simple equal-byte plan mixing the two adjacent widths around the budget, assigned by a fixed random seed.

This gives all 3,840 options, no inherited counts, protected heads, depth quotas or fitted accuracy weights. Freeze the rule. Replay F once to check whether its predicted forgetting and noise survive assembly. Evaluate F both cured and uncured.

**I expect the noise constraint to fail first.** Equal total noise allows the optimizer to sacrifice a few indispensable heads. C9 never tested that freedom. The other danger is that increasing closing probability destroys correct puzzle solutions.

### 2. Does placement still matter?

Yes, for some placements. C9u beats D9u by 20.5 points on MATH and only 0.5 on Zebra. But D9u was deliberately made unfavorable.

Run **DB7u** first. It answers whether an existing general-purpose allocation plus the cure already suffices. Also run a fixed random permutation of F’s widths, recalibrated and cured. That isolates the value of choosing *which* heads forget while preserving F’s counts.

### 3. Decision before scoring

I would preregister a two-point noninferiority margin, paired 95% intervals, and separate task results.

- **Solved:** Fu’s lower confidence bound against HX1017 exceeds −2 points, and Fu beats the simple cured controls. Matching HC is the stronger target. Uncured F matching HX1017 would establish the allocation explanation independently.
- **Not solved:** F fails, or the intervals cannot establish the required comparisons.
- **Wrongly posed:** Simple cured controls reliably match HC too. Then the useful discovery is the cure, and explaining HX1017’s special allocation matters mainly for the uncured codec.

One seed establishes this only for the stated benchmark.