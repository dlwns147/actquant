# E-0128 p65 — One-currency joint DP with ALL state group costs measured by JSD at stride 16 (no gradient fill-in)
User rules: G-51 NO stride 1 anywhere; G-52 the plan must rest on OUR measured JSD costs, gradient only as diagnostic.
Executor: sonnet. Budget <= 16 GPU-h. Lanes: Slurm shared pools ONLY (A100-80GB/H200, H200-ZT, RTXPro6000; all idle;
model /SSD/huggingface/Qwen/Qwen3.5-4B); gs15 is busy with p64 — do not use it. Write results/probes/p65.md (Korean,
paired SE) + report.md p65 section; jobs.jsonl lines. Executors cannot wait: smoke one cell, launch detached jobs, end;
the PI relaunches you.
Why: p62 (one-currency joint DP: KV unit JSD + state JSD, no alpha) tied the incumbents (72 MB -1.4±1.4, 82 MB +1.8±1.2,
93 MB +1.1±1.4), but its state costs were mixed: 48 groups x widths 2/3/4 measured by stride-1 JSD, everything else filled
in from scaled Eq. 8 (gradient). That violates both rules above and mixes two cost sources.
Do: measure the state JSD cost of every one of the 96 head groups (8 heads each) at widths {2,3,4,6,8} (others fp32 /
PW-S8 as in p62's state measurement; GGA+PW codec fq125, PW on), stride 16 (state re-rounded every 16 tokens), W4 + K3,
the 128 contiguous WikiText-2 windows of p47, teacher as in p62; paired SE per cell over windows. Batch windows
(prompts/executor.md Throughput rule). Report: fraction under 2 SE, monotonicity, Spearman vs p62's stride-1 costs on the
48 shared groups and vs Eq. 8 (diagnostic only).
Then rebuild the p62 joint DP with ONLY these JSD state costs + p62's KV unit JSD costs (same DP, menus, budgets 72 / 82 / 93
MB measured peak), and run accuracy (p52 pipeline, MATH p12 dev, seeds 6-9 and 10-13) vs the p62 plans and vs JG72 / DG82 /
D93. Every comparison line starts "differs: ...; same: ..." (here differs: state cost source; same: KV costs, DP, codec,
budgets, items, seeds). State the measured peak of each plan.
Rules: no filesystem-wide grep/find; never sacct, scontrol write batch_script, pkill -f, pgrep -f; never read HF_TOKEN;
kill exact PIDs, cancel only own jobs; each job its own new log; delete own temp files.

## Continuation (PI, 12-17 08:1x)
gs15 GPUs 4, 5, 7 are now free and reserved for p65 (p64 analysis/accuracy uses 0, 1, 2; never 3, 6). Your Slurm shards
1817860-1817863 are still PENDING: cancel those four (own jobs only) and run the same shards on gs15 GPUs 4/5/7 inside
aqrl_main (as root; each its own new log), keep 1817858/1817859 running. When all 8 shards are done (or in a detached
waiter), run ana_p65.py and mkp65.py, then launch the accuracy runs on gs15 GPUs 4/5/7 with p52acc.sh (seeds 6-9 and
10-13). End after launching; the PI relaunches you for the read.

## Continuation 2 (PI, 12-17 08:4x)
All 8 shards are done (Slurm s0-s3 rc 0; gs15 chains s4-s7 EXIT rc 0). Now: run ana_p65.py and mkp65.py, write the
results, then launch accuracy on gs15 GPUs 4, 5, 7 (p52acc.sh; seeds 6-9 and 10-13; 72 / 82 / 93 MB plans), plus Slurm
pools if a Slurm accuracy path exists. Append an eta line per accuracy run. End after launching.
