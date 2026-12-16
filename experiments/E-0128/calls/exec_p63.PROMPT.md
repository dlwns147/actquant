# E-0128 p63 — Complete the deployed stride-1 state costs (p61 method) for the 48 unmeasured groups and widths 6 / 8
Why: p62's one-currency joint DP ties at 82 / 93 MB but still loses at 72 MB (C72 72.9 vs JG72 76.9, -4.0±1.7, seeds 6-9).
Half of its state costs (48 groups x {2,3,4}) and ALL width-6/8 costs were Eq. 8 scaled by a per-width median whose
spread is 2-3x, and width 6/8 used the width-4 scale (width-6 cost came out ~12x the p47 value). Replace the
assumptions by measurement. Executor: sonnet. Budget <= 8 GPU-h. Write results/probes/p63.md (Korean) + report.md p63
section; jobs lines. Executors cannot wait: launch detached, end; the PI relaunches you.
Do (same code and protocol as p61: code/p61w.sh, D=128 only, W4, K3 KV, GGA+PW codec incl. 3-bit, the 128 p47 windows,
one group at width b, rest fp32 state, base = K3 + fp32 state, stride 1 over the last 128 tokens):
1. Cells: the 48 groups p61 did not measure x {2,3,4}, and all 96 groups x {6,8}. Smoke one cell first; report units/s.
2. Then (relaunch) rebuild the p62 state cost table with every cell measured (no scale), report how many 6/8-bit cells
   are under 2 SE, the Spearman with p62's scaled table per width, and build C72m / C82m / C93m with the p62 code
   (code/mkp62.py), same bytes as C72/C82/C93; report how the plans change (width histograms, KV/state split). Launch
   their accuracy (p52 pipeline, seeds 6-9 and 10-13) vs P62JG72r / P62DG82r / P62D93r (+ s10 comparators).
Lanes: gs15 GPUs 0 and 4 free now (< 100 MiB twice 40 s; never 3, 6; others free up as p62 / p59 jobs end) + Slurm
pools (model /SSD/huggingface/Qwen/Qwen3.5-4B inside Slurm). Shard cells over all free lanes. Rules: no filesystem-wide
grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN.
