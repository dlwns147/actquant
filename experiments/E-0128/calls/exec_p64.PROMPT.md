# E-0128 p64 — Head-level state JSD costs from a LOW-BIT base (all heads 2 bit), strides 128 and 16
User (12-17 06:0x, G-51): "기준점 해봐 ... stride 1은 그만 좀 제안하고 다른 값으로 테스트 해보든지". NO stride 1 anywhere.
Executor: sonnet. Budget <= 10 GPU-h. Write results/probes/p64.md (Korean, paired SE) + report.md p64 section; jobs
lines. Executors cannot wait: smoke, launch detached waiters, end; the PI relaunches you.
Why: head JSD costs measured from an fp32 base (p51, p55) were mostly noise (46-87 % under 2 SE; monotone only 58 %)
and head DP collapsed (-16.9 vs group). From an fp32 base one head's change is tiny, and the base is not the regime the
DP decides in (most heads at 2-4 bit). Measure instead the GAIN of raising one head from 2 bit while all other state
heads stay at 2 bit: the DP's real question "which heads leave 2 bit".
Setup: W4, K3 KV, GGA+PW codec with PW-S8 incl. 3-bit (fq125 width 3 now allowed), the 128 contiguous WikiText-2 windows
(p47 protocol), teacher = W4 student with fp32 state? -> NO: teacher = same W4 + K3 model with fp32 state (as p47), base
B2 = every state head 2 bit. Cells: each of the 768 heads raised to 3 and to 4 bit (and to 8 bit for a 96-head
sample), gain = JSD(B2) - JSD(B2 with that head raised), paired over windows. Strides: 128 (as p47) and 16 (state
re-rounded every 16 tokens; closer to deployment). Batch windows (prompts/executor.md Throughput rule): one batch shape
for base and cells, recompute only the changed layer onward if the code allows; smoke one cell, report units/s and the
projected GPU-h; if 768 x 2 x 2 does not fit, do stride 16 on a 384-head sample (every second head) and say so.
Report: fraction of gains under 2 SE (vs p51 fp32-base costs), monotonicity gain(4) >= gain(3) >= 0, Spearman with
gradient head costs (calib152 Eq. 8, widths 2->3, 2->4) and with p51 head costs, stride 128 vs 16 agreement, sum of the
8 head gains vs the group gain measured the same way for 12 groups (additivity from a low-bit base).
Then build head-DP state plans from these gains (menu {2,3,4,6,8}; widths 6/8 from the gradient head cost scaled at
4 bit, say so) at 7 MB and 9.09 MB, same bytes as P52DB7 / P52DB9p09, and run accuracy (p52 pipeline, K3, seeds 6-9 and
10-13) vs P52DB7 / P52DB9 (+ s10) (gradient head DP, menu B). Each line "differs: ...; same: ...".
Lanes: gs15 GPUs 0, 1, 4 free now (< 100 MiB twice 40 s; never 3, 6) + Slurm pools (model /SSD/huggingface/Qwen/Qwen3.5-4B).
Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN; each job its own new log.
