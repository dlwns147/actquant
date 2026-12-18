# E-0155: does replaying whole state plans on long non-benchmark traces order equal-byte 7 MB plans better than GGA Eq. 8?

## p1 — whole-plan replay, 21 plans (status: stopped at smoke; no scores)
Stop rule hit: fp32 against itself = 3.9e-10, not exactly 0, after one fix (teacher dumped through the batched scorer). H7 / HG7 / DB7 reproduce p76 to 3e-7 relative. Cell time 131 s; K3-off arm works with `P68_NOKV=1`. Main run, freeze and scoring not started. Details and the decision needed: `results/probes/p1.md`. Run ids `E-0155-p1-*` in `jobs.jsonl`.
