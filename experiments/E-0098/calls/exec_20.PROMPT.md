# Executor: E-0098 exec_20 (engine98u: maximize batch, show throughput vs batch for every joint arm)
Executor: opus — new code (paged / shrunk arenas, larger slices) whose correctness a codec-oracle test must certify

You build and measure, then stop. Append "## exec_20" at the end of experiments/E-0098/report.md. Project root
/login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~45 min in all; detach longer runs.

## User 12-13 03:5x: "엔진은 batch 를 늘려서 최대한 최적화를 한 결과를 보여줘야지"
Read "## exec_19" first. engine98u runs every joint arm at MF 352-512 (KV arms 5.7-6.3K tok/s, state arms 3.5-3.8K on RTX PRO 6000).
The batch is capped by per-row arenas sized to Tmax (prompt + cap 16,384): e.g. U4 KV 161 MiB per row, so S5 stops at MF 416, although most
rows are far shorter than Tmax at any moment (MATH mean output ~8.7K).
## This call
1. Throughput-vs-batch table for every joint arm (R, K, K2 with fp32 state; S5, K3S5, K2S5 with GGA+PW): tok/s sustained on the 512-item
   MATH cap-16K workload (or a fixed 10-min window) at MF 128 / 256 / 384 / 512 and the largest that fits, one gs15 GPU per run. Also step ms
   and GPU memory at each MF. This is the table the user asked for.
2. Raise the ceiling: rows must not reserve Tmax each. Options, pick what gives the most rows soonest: paged / block-allocated KV arenas that
   grow with each row's length (allocate in 128-token groups, the g128 packing unit), or a shared pool with per-row block tables in the
   attention kernel; admission control that keeps the pool full without OOM; fp32 GDN state only for fp32-state arms. Target MF 1,024+ for
   KV2 / state arms if memory allows; measure tok/s at the new maximum.
3. Then the remaining state-arm gap at the new batch (exec_19 profile at MF 512 is on gs15 /SSD/actquant_rloop/E-0098/x19/): name the top
   ops and fix the largest if it is a codec / launch cost.
4. Acceptance (D-081) for anything new: stored KV / state == codec oracle on 2 items per arm type; teacher-forced top-1 >= 98 % vs engine98u.
## Rules
- New files only (engine98v.py ... no name collision with run98v.py / vllm98: call it engine98w / run98w / bench98w). Never edit files other
  code imports. gs15 GPUs with < 1 GiB used (GPU 3 is another user's; E-0108 HELMET jobs may hold GPUs 0-2 and 4-6 for ~30 min). Append
  launch / submitted / end lines to experiments/E-0098/jobs.jsonl. Never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh,
  ~/.claude.
## Report: the throughput-vs-batch table per arm (current engine98u and the new engine), max MF, memory, acceptance, profile, how to run.
