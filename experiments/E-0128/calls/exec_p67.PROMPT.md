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
