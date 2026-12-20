# E-0179 gate 1: termination-sensitivity width cost vs Eq. 8 on 16 equal-byte plans (12-20 19:1x)
Cost tables frozen before any comparison: results/agg/cost179.npz sha256 26e3d667...a6 (agent built them without reading accuracy or cap data).
c1_{h}(b) = mean_t (g_t . d_{h,b,t})^2, g = d log(1-p_close)/d h_j ; c2 same with g2 = d log p_close / d h_j ; d = projected readout error under
quad/PW replay (rep179), 12 non-benchmark traces (split178, 4016 reads). Plan cost = sum_h c(b_h) (16/32-bit heads cost 0).
Truth: E-0172 p1 missing-exit share (no </think> within 16,384 tokens), 512 non-benchmark DeepScaleR prompts x 2 seeds, 16 plans at
6,997,856-6,998,368 B, E-0169 control path (nearest rounding; NOT quad: codec mismatch with the cost tables). Paired SE ~0.7-1.1 pp.
Script: code/gate179.py (run on gs15). "Resolved" pair = |miss diff| > 2 pp (~2 paired SE).

| cost | Spearman vs miss | resolved pairs ordered right | where C2 and Eq. 8 disagree |
|---|---|---|---|
| C2 (log p_close) | +0.40 | 47/63 | C2 right 24/26 |
| Eq. 8 (GGA) | -0.22 | 25/63 | |
| C1 (log(1-p_close)) | -0.61 | 11/63 | |
Without G7 (C2 outlier 27.7, 32 heads at 16 bit): C2 +0.27, 34/50; Eq. 8 -0.45, 13/50; disagreements C2 right 23/25.
Reading: C2 passes the pre-set gate (orders measured exits better than Eq. 8, incl. pairs where they disagree); overall rank correlation is
weak (0.27-0.40), so it is a better direction, not yet a precise model. C1 is anti-ordered: weighting reads by p_close fails.
Not independent: the 16 plans' exit shares were measured before (E-0172) and HX1017 vs DB7 was known; codec mismatch (quad tables vs
nearest runs); teacher argmax matches the sampled stream at 83-93% of reads (streams are sampled, not greedy); 9/11 captures used
CAP_MML=11264 / util 0.85 overrides.
