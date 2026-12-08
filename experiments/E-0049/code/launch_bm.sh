#!/bin/bash
# launch_bm.sh — fix round exec_5 (audit_2): the byte-matched arms, teacher-forced on the 200 saved traces.
# Exactly 6 shards (E-0049-bm-s0..s5), 3 per GPU on the assigned gs15 GPUs 6 and 7, each a detached job (code/job.sh).
set -u
cd /SSD/actquant_rloop/work/rloop || exit 1
for k in 0 1 2 3 4 5; do
  g=$([ $k -lt 3 ] && echo 6 || echo 7)
  bash experiments/E-0049/code/job.sh E-0049-bm-s$k $g "python3 -u experiments/E-0049/code/run_bm.py --shard $k/6"
done
