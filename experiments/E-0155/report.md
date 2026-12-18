# E-0155: does replaying whole state plans on long non-benchmark traces order equal-byte 7 MB plans better than GGA Eq. 8?

## p1 — whole-plan replay, 21 plans (status: stopped at smoke; no scores)
Stop rule hit: fp32 against itself = 3.9e-10, not exactly 0, after one fix (teacher dumped through the batched scorer). H7 / HG7 / DB7 reproduce p76 to 3e-7 relative. Cell time 131 s; K3-off arm works with `P68_NOKV=1`. Main run, freeze and scoring not started. Details and the decision needed: `results/probes/p1.md`. Run ids `E-0155-p1-*` in `jobs.jsonl`.

## p2 (2026-12-19): whole-plan replay of 21 plans — UNDECIDED
Replay distance (K3-on) Spearman 0.715 on 210 pairs against Eq. 8 2K 0.638 and C_w 0.681; paired difference +0.077 [-0.146, +0.357]. Between the fixed thresholds (0.64 / 0.91): undecided. 11 of the 12 E-0154 misorders are right under replay (Eq. 8: 3). K3-off gives nearly the same (0.713, plan-level Spearman with K3-on 0.997). NLL change 0.721. Split-half reliability of the score 0.993. fp32 against itself 3.9e-10 (accepted by the amended check). Details: results/probes/p2.md.
