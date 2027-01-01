**Run D and a small J screen together.** D is cheap, but I expect it to fail the two most informative comparisons. J tests a different hypothesis and deserves an independent verdict.

### Corrections to the draft

- **Og − Op:** +3.75 [0.9, 6.6] is correct for step 383. With the replacement 8K draws it becomes +2.2 [−1.0, 5.4] (step 389). At 4K it is −4.2 [−9.2, 0.8]. Freeze the original comparison and report both checks. The claimed superiority is fragile.
- **Of − Og:** −5.7 [−9.9, −1.5] is conditional, post hoc, with different surviving populations (419). The unconditional gap is −7.25 [−11.8, −2.5] (399d). The write rules differ from token one. Neither comparison identifies the effect of switching at the cut.
- **Controls:** Oh +4.5 and Oy +3.81 are correct, using their respective recorded draws. At 8K Og beats @5 by 13.8 [7.4, 20.1], @4 by 19.5 (383). Inside @5’s reach the lead is 7.2 [0.2, 14.0].
- **Counters:** Oa − On +2.68 [1.06, 4.25], Og − H +3.55 [1.64, 5.45] (388), Oz − Og +1.02 [−0.23, 2.25] (matched batch, 399c). On lines both wrote the first two are +3.21 [1.80, 4.60] and +2.62 [0.58, 4.60]. Add the matched KV-kept-at-4 − Og +2.01 [0.57, 3.41], common lines +1.50 [0.31, 2.71].

### What the screen can establish

Separate finishing from content. A perfect main-task ranking can reward earlier stopping alone. Report ending rates and common-line accuracy separately. Never select jointly surviving texts for the primary estimate. Report coverage and repeat on common support as a sensitivity check.

The sampled log ratio estimates a truncated-sampler expectation. Substituting −H(q) for log q changes that expectation and can **increase** variance by destroying cancellation. Keep the ratio, reduce variance through pairing and shared prefixes. Oz includes coded state and KV. Check engine disagreement on uncoded runs instead. Verify token alignment and full-softmax conventions before scoring.

### Predictions before measurement

Lower D should favor Op at both lengths (fixed-text ratio 1.70), Of (roughly .41 times every-write KL), Og over Oh and Oy (less damaging cuts), and Og over both PM variants (less premature compression). Expect Og over Ol and Ot early, little Ol–Ot separation after both drop, and no reliable reversal. On counters expect Oa over On, Og over H, retained KV over Og, and Oz over Og, because delaying or avoiding cuts preserves the reference distribution. The last preference may substantially overstate the answer gain.

```text
PAIRS
Qwen .50. Main Og–Op, Og–Oh, Og–Oy pooled 8K/16K,
Of–Og and Og–@5/@4 at 8K. Counter Oa–On, Og–H,
KV4–Og. Report Oz–Og, 4K Og–Op, replacement draws
and all step-406 pairs by length and pooled.

WINDOW
First 2,048 generated positions from earliest scheduled
cut of either arm, within common capacity. Of starts at
token one. Average available positions per text. Report
empty windows, full common horizon and all tokens separately.

STATISTIC
D = mean(log q − log p). Equal items, equal lengths.
Bootstrap 10,000 paired items within task and length,
keeping all draws together. Two-sided 95% intervals.

BAR
Separate main and content verdicts. Pass requires every
required direction supported. Any supported reversal fails.
Otherwise open. Both must pass before search. No chance
claim from correlated pairs. Failure retires this estimator.

J
Run now on Og/Op/Of at 8K, Og/Op at 16K and Oa/On
on counters. Eight fixed W4 traces per cell. Replay from
prompt through window midpoint. Force answer opening
(or next counter value). Score own W4 continuation against
seven same-format alternatives, including own in denominator.
s = mean candidate token log probability.
J = mean(s_own − logmeanexp(s_all)). Higher wins.
Same bar on tested pairs. 56 prefix replays plus 448
short branches. Budget 2 GPU-h estimated, pilot and cap
D+J at 3 GPU-h. Incomplete screens remain open.
```