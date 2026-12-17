# E-0138 p3 — offline: is C's worse plan a layer-scale effect or within-layer reversals? (no decode, no GPU)
Basis: reading process/readings/E-0138-p1/reading.md
Follows: next
Analysis: p1 RETIRE: plans from B (-8.75) and C (-18.75) are worse than A at equal bytes although C's prices are reproducible
(split-half 0.992) and agree better with p76 within layers 0-5. C moved bits out of layers 0-5 (mean width 3.55 -> 2.98, layer 0
4.69 -> 3.38) into 18-23; C/A median price ratio by band 0.030 / 0.156 / 0.351 / 0.292. If only relative layer scales differ,
A and C share within-layer optima at equal layer byte totals; strict within-layer reversals would rule out a scale-only account.
Derivation: lht1 A2 (review_1: not certified for layers 0-6 under K3 nor saturated 2-3-bit heads; report per-layer).
Stop if: after this analysis (reading stop_if): no decode, no hybrid plan, no layer-multiplier tuning on MATH; B and C stay retired.
Already measured: experiments/E-0138 p1 (results/stage1/*.npz cost matrices A/C, results/plans/bits_A/B/C.npy, plans138.json).
Executor: sonnet. CPU only (login node is fine for numpy; no GPU).
Work (reading design, exactly):
 1. For each layer, minimum cost at each feasible exact layer byte total under A's and under C's matrix (width menu {2,3,4,6,8},
    the byte table of mkp138.py), keeping all tied optima.
 2. At A's and at C's realized layer totals: do A and C admit a common within-layer optimal assignment? List strict within-layer
    reversals (a same-byte reassignment inside one layer strictly cheaper under the opposite matrix), by layer and width transition.
 3. Cross-evaluate the saved plans at their own layer totals.
 4. Using the existing DP as an optimality check: do positive per-layer multipliers exist that make A's allocation optimal under C
    (LP feasibility on the layer-total exchange conditions)? Report the multiplier ranges if feasible.
Results, decided now: common conditional optima + feasible multipliers -> "layer scale alone explains the allocation change"
(the math work goes to identifying comparable layer costs); strict reversals -> scale-only ruled out for those decisions (work goes to
exact replayed width responses and the lht1 validity boundary). Neither establishes the cause of the accuracy loss.
Write results/probes/p3.md (Korean) + report.md; answer first; differs/same per comparison. Commit.

## Site (12-18)
The login node is down: run on gs15 (this container), CPU only; do not touch GPUs (E-0138 p2 runs on GPUs 1 and 5, E-0140 p1 on others).
