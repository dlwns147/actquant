# E-0128 p79 — How long, and how many traces, does state pricing actually need? (evidence from data we already have; no new GPU grid)
Basis: reading process/readings/E-0128-p76a; user 12-17 23:2x: "긴걸할거면 그에대한 근거를 가지고 하고 할때도 최소한으로 하는걸
제안해야지". p77 (long-trace gradient) and p78 (JSD x error lifetime) are running on 24 traces up to 16K; this probe sets the
minimum they (and any later method) should use, from existing measurements only.
Executor: sonnet. Budget <= 1 GPU-h (analysis; a GPU only if a missing number needs one short run). Never gs15 GPUs 3, 6.
Data (gs15 aqrl_main /SSD/actquant_rloop/E-0128 and the rloop repo):
 - p72 per-position whole-plan JSD (results/p72/cells_s{6,7,8}/*.npz; 360 MATH traces; H7, DB7, HG7, H9, DB9).
 - p76 whole-plan JSD on 24 DeepScaleR traces (p76/cells_c24_tf6 or the step-3 cells) and the 192 single-head 2-bit costs of
   layers 0-5 (p76/cells_c24_wA*), with per-token or per-bin JSD if stored.
 - p29 head memory lengths (gate-only) and the accuracy results (H7 37.9, DB7 46.7, HG7 53.5 at 4.45 bits/value).
Questions (each with a number and its SE / CI):
 1. Length: truncate scoring to the first L generated tokens, L in {512, 1K, 2K, 3K, 4K, 6K, 8K, 16K}. For each L: does
    whole-plan JSD order H7 > DB7 > HG7 (paired z per pair), and the Spearman of single-head costs (192 heads) with the 16K
    ranking. Minimal L = smallest L where both the plan order holds at > 2 SE and head Spearman >= 0.9.
 2. Traces: at that L, how many traces (subsample 4, 8, 12, 16, 24 with bootstrap) keep the plan order at > 2 SE and
    head Spearman >= 0.9.
 3. Mechanism check: is the needed L consistent with head memory lengths (share of heads whose gate-only memory or measured
    lifetime exceeds L)? Say which heads' ranking changes most between L=512 and 16K and their memory length.
 4. Cost: the token count (and GPU-h at the p76 / p77 rates) of the minimal setting vs 24 x 16K; the speed-up.
Write results/probes/p79.md (Korean) + report.md p79 section; answer first: the minimal (L, number of traces) with its
evidence, or that no truncation keeps the order. Commit.
