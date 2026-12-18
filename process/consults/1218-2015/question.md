# The user's question (2026-12-18, verbatim)
"내가 JSD 를 제안하긴 했지만 JSD 를 꼭 써야하나? 모델링에 의해 더 좋은게 있으면 그걸 써도 되는데" / "그니까 score 로 꼭 JSD 써야하냐고"
(I suggested JSD, but do we have to use it as the score? If the modeling gives something better, we may use that.)
Decision it serves: which score of a state precision plan (a) the cost model should predict and (b) plans should be judged by, for the goal G-80 (a state cost model better than the published ones) and the charter's acceptance (paired accuracy on long generation at equal memory).
# Facts
- Same bytes, K3 KV: DW82 (state widths from teacher-forced JSD costs) vs DG82 (from the squared-gradient cost, same 96 groups). On the deployed decode path DW82 has the lower whole-plan JSD to the bf16 teacher (18.66 vs 22.10 x1e-4, paired -3.44 +- 0.31; lower at every stride), yet lower accuracy (results/p27_acc.md; results/step4.md, step5.md). Same order for JW72 vs JG72. Development items, generation capped at 16,384.
- E-0152 p3/p5 (results/): JSD to the fp32-state reference: base 0.0267. Any swap at an early layer moves the output by about 0.017 JSD; distances between plans follow "all downstream errors redrawn" within 2.4% / 8.6%; loss changes of adjacent swaps do not repeat between two documents (Spearman 0.05).
- JSD and KL share the same second-order form around the reference (the Fisher quadratic), so for small errors they rank alike; sqrt(JSD) is a Hilbert distance.
- GGA's cost uses squared gradients of the label loss; no state cost here has been shown to rank equal-byte swaps (E-0152 p2).
- All JSDs here are teacher-forced and use the post-sampler top-20/top-p 0.95 distributions (E-0152) or the harness of E-0128.
- Accuracy of DG82 vs DW82 (results/E-0128-p39.md, 120 development items, 10 seeds): DG82 higher by +5.06 +- 2.15 points pooled with between-job variation; fresh seeds 6-9 alone +4.17 +- 1.55. (results/p27_acc.md does not exist; use p39.)
