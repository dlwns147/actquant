# E-0128 p67 — Single-head state JSD gains with a LONGER measured window (pilot), no bundles
User (12-17 11:0x, G-53): "answer length 를 늘려서 측정하든 stride를 줄여서 측정하든 하면되지 왜 계속 head를 묶어서 보려는 거임".
Rules: G-51 no stride 1 anywhere; G-52 JSD only (gradient = diagnostic).
Executor: sonnet. Budget <= 6 GPU-h. Lanes: gs15 GPUs 5 and 7 ONLY (aqrl_main; 0/1/2/4 run p66 accuracy; never 3, 6).
Write results/probes/p67.md (Korean, paired SE) + report.md p67 section; jobs.jsonl lines with eta. Smoke first; launch
detached; end; the PI relaunches you.
Why: p64 single-head gains (all-2-bit base, one head raised; 128 WikiText windows x 2048 tokens, stride 128) are 84-89 %
under 2 SE (median gain ~0.4 SE). Stride 16 (p64) did not help (88 % under 2 SE). Two untested reasons the window could
be too short: (a) a recurrent state's quantization error accumulates, so a head's damage may GROW with the number of
tokens after it (MATH answers run to 16K); (b) more scored tokens shrink the SE. Separate (a) from (b).
Design: same harness as p64 (code/p64gain.py path, W4 + K3, GGA+PW fq125 with PW, all-2-bit base B2, stride 128; also
stride 32 for the long arm if the budget allows). 64 heads = p64's 64 heads with the LARGEST |gain|/SE plus 32 random
(fixed seed; list them), widths {3, 8}. Arms, each scored per window and paired:
  L2k  = p64's numbers (reuse; 128 windows x 2048).
  L8k  = 8192-token windows from a long-document corpus already on disk (e.g. the gov_report / narrativeqa long docs the
         repo loads; WikiText-2 test is too short for 128 x 8192), 32 windows (same total tokens as L2k), score the
         whole window AND the last 2048 tokens separately (the latter = same scored count as L2k but 6K tokens of history).
  If cheap enough: L8k with 128 windows (4x tokens).
Teacher: same as p64 (W4 + K3 model, fp32 state); if full-vocab teacher logits do not fit for 8192, compute teacher on the
fly per window or keep top-k, and say which.
Report per arm: median gain / SE, fraction under 2 SE, gain(8) vs gain(3) monotonicity, Spearman of head gains across arms
and with p66 regression effects. Answer in one line first: does a longer window raise single-head signal enough
(target: most heads above 2 SE) — via larger gains (history) or smaller SE (tokens)?
Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN; kill exact PIDs; own new logs;
delete own temp files.

## Addition (PI, 12-17 11:1x; user G-54 "노이즈 이상으로 하게할 생각을 해야지": design the measurement to get above noise)
Add, in the same runs where possible, a DIRECT-DIVERGENCE arm: per window, score JSD (and KL) between the base B2 output
and the cell output (only that head raised), instead of the difference JSD(B2, teacher) - JSD(cell, teacher). The
difference of two large near-equal numbers is what drowns a single head (median gain ~0.4 SE); the direct divergence is
always >= 0 and its SE is set by the head's own effect (this is cak1's unit cost c_u, measured at the plan's operating
point). Report its fraction above 2 SE, its Spearman with the difference-gains, with p66 regression effects and p65 group
costs, and it at 2048 vs 8192 tokens. If the direct arm is above 2 SE for most heads, say so first: it becomes the
single-head cost for the next head DP (accuracy vs P52DB7 / P52DB9).

## Continuation (PI, 12-17 11:2x)
Your launch has no direct-divergence arm (see "Addition" above; user G-54). Do not edit the running workers' files. Add it
as separate steps that run on gs15 GPUs 5/7 after (or between) the current shards, or on the idle Slurm RTXPro6000 /
A100-H200 pools if the harness runs there: per window, the base B2 output and each cell's output in the SAME forward
setup, scored as JSD(B2, cell) and KL per token (no teacher). Cheapest route first: if the cells' per-token data cannot
give it, rerun base + cells keeping the base's full (or top-k=64 + tail mass) probabilities per token for 2048 windows
(the p64 set: 128 x 2048, stride 128) and for L8k. Smoke one cell and report the direct value / SE for it before the
full run. Append jobs lines with eta. End after launching.

## Continuation 2 (PI, 12-17 12:4x)
All steps done (31 main done markers; direct arm ddone incl. dana). Run p67ana.py (difference arm) and read p67/dana.json;
fill results/probes/p67.md section 3 and report.md. Note from the dsmoke: direct JSD(B2, cell) for H_0_0_3 = 3.57e-3 and
H_0_0_8 = 3.60e-3 (z ~13), i.e. width 3 and width 8 give the SAME divergence: the direct arm at the 2-bit base seems to
measure the re-rounding cascade (any change of one head moves every other 2-bit head), not the head's damage. Test that
explicitly: across all heads, ratio D(8)/D(3), Spearman of D with the difference-gains, and whether D varies by head at
all beyond layer. Answer first in one line each: (1) does a longer window raise the difference-arm signal (history vs
token count)? (2) is the direct arm a cascade-size measurement? No new GPU runs; end.
