# E-0128 p74 — State cost measurement with the deployed PW codec (the cost harness never ran PW)
PI finding (12-17 19:0x, user asked "PW 다 갔다쓰고잇나?"): code69/strided128_p69(f).py runs every scored chunk as a PREFILL
chunk: fq125 apply_prefill (GGA, PW queue emptied) after each chunk; the PW decode kernel (MODE 1) only runs for 1-token
rows. So p65 / p69 / p71 / p72 / p73 costs are measured WITHOUT PW and with 4-32 roundings per window, while the MATH
accuracy runs (code52/run131.py, E125_FQ=1) round O every decode token with the 8-entry FP8 PW queue. Candidate cause of
H7's failure (mid layers 12-17 priced 4-13x too cheap vs p65, see process/observations.md 18:5x).
Executor: sonnet. Budget <= 6 GPU-h. Rules: no stride 1 (user, G-44/G-51) - keep chunks of 16; JSD only; never a quantized
base; no head groups; bits/value. Lanes: gs15 GPUs < 100 MiB twice 40 s apart (now 4, 5, 7 free; never 3, 6).
Setup checks in ONE smoke before any grid: ref vs ref = 0; cast-only ~ 0; widths monotone > 2 SE; s/cell profiled and the
grid wall-clock stated; and a NEW check: on 2 windows, your chunked path's carried state at each chunk boundary equals the
token-by-token deployed path (fused decode kernel MODE 1, PW queue) to fp32 tolerance.
Task:
 1. Deployment-exact chunked path: decode the scored region in 16-token chunks; outputs inside a chunk may use the chunk
    kernel, but the state carried across the chunk boundary must be exactly what 16 deployed decode steps produce (O
    re-rounded every token with GGA after the queue shift, 8-entry FP8 queue of (beta k, v)), computed from the 16 per-token
    (k, v, beta, g). Say what differs from deployment inside a chunk.
 2. With it, single-head costs (fp32, W4, unquantized other state, K3 on and off - one factor each) for 4 heads x 4 layer
    bands (0-5, 6-11, 12-17, 18-23), widths {2,3,4}, 32 windows; compare with p69 (stride 128, no PW) and p71 stride 16
    (no PW): does PW + per-token rounding reproduce the band pattern (layers 12-17 up vs 0-5)?
 3. Whole-plan JSD of H7, DB7, HG7, H9, DB9 with the new path: does it order H7 < DB7 < HG7 (accuracy 37.9 / 46.7 / 53.5)?
 4. If 2 and 3 say yes: full head grid (768 heads, widths {2,3,4,6}, 2-bit first, then the rest only for heads with a
    measurable 2-bit cost), head DP at 4.45 and 5.78 bits/value; accuracy MATH p12 dev K3 seeds 6-9 vs DB7 / DB9.
Write results/probes/p74.md (Korean) + report.md p74 section; answer first, differs/same per comparison.
