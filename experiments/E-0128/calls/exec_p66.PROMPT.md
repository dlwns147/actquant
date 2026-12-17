# E-0128 p66 — Head state costs by regression over random multi-head bundles (JSD only, from the all-2-bit base)
User rules: G-51 no stride 1 anywhere; G-52 plans rest on OUR measured JSD costs; gradient only as a diagnostic.
Executor: sonnet. Budget <= 10 GPU-h. Lanes: gs15 GPUs 0, 2, 4 ONLY (aqrl_main; 1, 5, 7 run p65 accuracy; never 3, 6).
Write results/probes/p66.md (Korean, paired SE) + report.md p66 section; jobs.jsonl lines with eta. Executors cannot
wait: smoke, launch detached workers, end; the PI relaunches you.
Why: p64 single-head JSD gains from the all-2-bit base are 84-89 % under 2 SE and a head DP built from them collapsed
(P64JD9 45.8 vs P52DB9 79.0, -33.1±3.0; P64JD7 20.4 vs P52DB7 46.7, -26.2±3.1), while 8-head group gains are additive
where they carry signal (p64: sum / group 0.98-1.07) and p65 group JSD costs are usable (ties p62 at 82 / 93 MB).
One head's change is too small to measure; a bundle of many heads is not. Estimate per-head costs by regression.
Design: reuse p64's harness (code/p64gain.py path, teacher_s128.pt, stride 128, W4 + K3, 128 WikiText windows, all-2-bit
base B2, GGA+PW codec fq125 with PW). Each cell raises a RANDOM set of 64 heads (uniform over all 768, fixed seed, each
head in ~equal numbers of cells; balanced design) from 2 bit to width w, w in {3, 4, 8}; ~600 cells per width (each head
appears in ~50 cells). Gain per cell paired over windows as in p64. Fit per width: gain ~ sum of head effects (ridge with
a small penalty chosen by 5-fold CV over cells; report CV R^2), bootstrap over cells for per-head SE. Smoke one cell
first; report s/cell and projected GPU-h; shrink to w in {3, 4} or ~400 cells per width if the budget does not fit.
Report: CV R^2 per width; fraction of head effects under 2 SE (vs p64's 84-89 %); additivity check on held-out cells;
Spearman of head effects with p64 single-head gains, with p65 group costs (summed to groups) and with Eq. 8 (diagnostic).
Then: head-DP state plan from the regression effects only (menu {2,3,4,6,8}; width 6 interpolated between 4 and 8 and
say so), at 7 MB and 9.09 MB, bytes equal to P52DB7 / P52DB9p09; accuracy with p52acc.sh (K3, seeds 6-9) vs P52DB7 /
P52DB9 and vs P64JD7 / P64JD9. Every comparison line: "differs: state cost source (regression over bundles vs ...);
same: head DP, menu, bytes, W4 + K3, codec, items, seeds".
Rules: no filesystem-wide grep/find; never sacct, scontrol write batch_script, pkill -f, pgrep -f; never read HF_TOKEN;
kill exact PIDs only; each job its own new log; delete own temp files (p64/urun plans can go once p64 is read).

## Continuation (PI, 12-17 10:3x)
All p66 shards are done (52 done markers incl. smoke; all workers exited). gs15 GPUs 0, 1, 2, 4, 5, 7 are all free now
(never 3, 6). Run ana_p66.py and write the results; build the 7 MB and 9.09 MB plans with mkp66dp.py; launch accuracy
with p52acc.sh for seeds 6-9 AND 10-13 (four runs, one GPU each) vs P52DB7 / P52DB9 (+ s10) and P64JD7 / P64JD9.
If CV R^2 is near zero (regression found no signal), still run the plans but say so first. Append eta lines. End after
launching.
