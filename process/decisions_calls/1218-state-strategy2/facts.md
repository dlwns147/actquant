# Facts
- Closed since the last review: stc1 (growth control by recursing part of the value columns: guarantee weaker than deleting the head, PARK); rwe1 (clamped accumulated readout cost: valid, reduces to clamped replay, PARK; its measured live version C_w: 0.681 vs Eq. 8 0.638 on 210 pairs, difference +0.043 [-0.070, +0.126], unresolved, no variant; e154_p1.md); irl1 (recall information loss: valid; for a fixed network it equals a forward-weighted readout MSE, target a convention; irl1_review_1.md).
- Earlier: srp1, tvs1, vsp1, drr1, lht1, csx1 gave no separable or affordable rival to Eq. 8 (knowledge/derivations.jsonl statements: additive local costs keep Eq. 8's choice, or the estimator is out of reach).
- Incumbent: DP over GGA 2K Eq. 8: Spearman 0.90 over a broad plan range, 0.638 near 7 MB. Archive (21 plans, 210 pairs): smallest gain detected 80 % of the time +0.27; without Eq. 8-built plans it can only refute.
- The 7 MB accuracy gap is a cap-hit gap (312 of 319 pairs >= 80 %).
- E-0153 p5 (stored MATH text, CPU): capped rows that state the right answer as a conclusion and never stop carry 48 % [32, 62] of the cap gap; boxed answers only 7 % [4, 11]. Finished-correct rows also state the answer a median 2,862 tokens before the end. Spearman of accuracy across plans with the stated-then-capped rate -0.76, with the never-stated rate -0.91. Description, not cause.
- E-0073 (codec level, 78 BF16 closing traces): drop of log p(stop) at the closing position has the wrong sign for two codecs; whole-trace teacher-forced NLL ranks cap rates at .77 / .89 / .93.
- C_w's unweighted version 0.482; full-sequence-gradient version 0.677; all local quadratic readout scores tried sit between 0.48 and 0.68.
- KV: no first test since E-0137; frontier row 1 is DEFECT (query-weighted allocation).
- Ruled out by the user: stride 1, 2-bit-base costs, head groups in state costs, benchmark-defined cost, JSD as a required score, gradient costs presented as ours.
Math target: an equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8. Open step: none of the local readout costs carries the decision that fails (finishing by the cap).
