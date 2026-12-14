# Executor: E-0124 probe p1b (speed up p1's queue with Slurm RTXPro6000; no verdict)
Read experiments/E-0124/report.md (p1: 31 JSD jobs queued by helper disp124b on gs15 GPUs 0,5 only, ETA JSD ~03:00, accuracy ~06:00) and prereg.md (incl. the D-103 addendum).
Slurm RTXPro6000 has 3 of our 4 slots idle (23:31) and that pool is bitwise-equal to gs15 (process/sites.md; E-0098 slurm98.sbatch / tools/slurm/vllm_job.sbatch). D-101: speed to the limit.
1. Add Slurm RTXPro6000 lanes (up to 4 jobs at a time) to the remaining JSD jobs and then the accuracy jobs, without changing any job's command or settings: either extend disp124b (kill only its exact PID, restart) or a second dispatcher that claims jobs through the same lock / done files so no job runs twice. Record `ran_on` per job; every JSD and accuracy row must come from RTX PRO 6000 (gs15 or Slurm RTXPro6000).
2. Known-answer for the Slurm lane: one JSD job already done on gs15 (e.g. j-PK-fp32_m128) re-run once on Slurm RTXPro6000 must be bit-equal; if not, stop using the lane and record why.
3. Update the eta lines (experiments/E-0124/jobs.jsonl) and the report status line.
GPU rules: gs15 GPU 7 is reserved for speed work; 3 and 6 are other users'. Cancel only your own Slurm ids. Foreground waits <= 10 min.
Rules: never run sacct, pkill -f / pgrep -f, find /; kill only exact PIDs you started or the named helper; never read HF_TOKEN (grep -v HF_TOKEN), ~/.ssh, ~/.claude, ~/.codex/auth.json. No docker prune.
- Korean, plain words; never wait for the user. Clean temp files.
