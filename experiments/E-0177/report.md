# E-0177: published state models on their native paths and caps vs Eq. 8 DP at matched caps (plan 1220-1342-G_80 S2)

status: running (p1: lock frozen, 18 preflight rows ok, main queue 36 lines launched on gs15 GPUs 1-7 at container 05:36; see results/probes/p1.md ## Continue)

## 12-20 17:12 result (p1 main, 441 MATH + 546 Zebra x 2 seeds; simultaneous 95%)
Eq. 8 DP (GGA's cost, our allocator) vs native published controls at matched caps:
- 7 MB vs GGA+PW: MATH +22.7 [17.2, 28.1] nearest, +39.0 [33.0, 45.1] with quad; Zebra +50.8 / +51.9.
- 9.1 MB vs STEP+PW: MATH +14.1 [9.3, 18.9] (quad +13.3); Zebra +4.6 [2.0, 7.1].
- 10.9 MB vs PACE-4/8: MATH +12.5 [7.5, 17.5] (quad +12.8); Zebra +1.7 [-0.1, 3.6] (quad +2.1 [0.4, 3.8]).
- Finished accuracy unchanged in every MATH contrast (|diff| <= 1.2): the whole gain is fewer caps. quad helps only at 7 MB (MATH +16.3; Zebra finished acc 98.3 -> 84.7 at d7q).
Caveats before any claim: STEP RC0/RC1 path parity not verified; PACE ran on its native engine (different sampler/batch) -> 10.9 MB contrast is reference only. Credit = allocator over a published cost, not our cost model (G-80 still not met).
