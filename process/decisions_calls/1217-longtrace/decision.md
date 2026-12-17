# Decision: next start for D1 state pricing after p72/p74 (E-0128), 12-17 20:2x
New facts: p72 - teacher-forced JSD on MATH reasoning generations (reference = fp32-state W4 K3 generations of the p12
dev items, 360 rows, full length to 16K, 16-token chunks, PW, K3) orders plans as accuracy does: H7 6.83 > DB7 5.49 > HG7
4.94 (e-3), accuracy 37.9 / 46.7 / 53.5. H7 separates after 2K tokens (8-16K: H7-DB7 +2.27e-3); in 0-512 H7 is better.
WikiText (p71/p74, with or without PW, K3 on or off) keeps DB7 worse than H7 (> 5 SE) = wrong order. p74: PW replay
path valid (deviation = 1-ulp chaos), PW doubles JSD but does not change ranking. p75 (768 heads re-priced on WikiText
with K3 on) is in its smoke/grid. Caveat (Codex 1217-statecost): verdict items may not price heads.
Options:
 A. Continue p75 as is (WikiText windows, K3) to its accuracy 2x2. ~10 GPU-h. Changes: whether K3 pricing alone fixes it,
    though WikiText ordering of whole plans is wrong in every variant so far.
 B. Long-trace head pricing: generate fp32-state reference reasoning traces on CALIBRATION math items disjoint from the
    verdict items (e.g. MATH train / other split), then single-head costs on those traces (16-token chunks, PW replay, K3),
    positions to 8-16K, staged (2-bit first); head DP; accuracy on held-out items vs DB7 / HG7 / H7. Stop p75's grid.
    ~15-20 GPU-h; needs a trace set (~1-2 GPU-h generation).
 C. Both: keep p75 grid on half the GPUs, B on the rest; compare the two cost vectors' rankings per layer band.
 D. Another goal: math model eps_safe (no GPU) / D3 packed-state throughput first test.
Portfolio: last starts all E-0128 state pricing; D1 method missing.
