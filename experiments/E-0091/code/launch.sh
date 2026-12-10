#!/bin/bash
# E-0091 rev 6 launch of the dense UNIFORM arms (fp16, w4kv4, w4kv2) on engine93: one detached job per GPU, each running code/lane6.sh (shared unit
# queues). Refuses without prereg.lock or a second lane on the same GPU. A lane added later (more GPUs) shares the queues (claim files in raw6) and joins the rest phase. The knap / grid 5.155 arms (code/launch_knap.sh, guard: E-0093 results/s6/PASS) and
# the hybrid arms (code/launch_hybrid.sh, E-0093 step 8) are separate launches.   bash code/launch.sh 2 4
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
[ -f prereg.lock ] || { echo "no prereg.lock"; exit 1; }
[ $# -ge 1 ] || { echo "usage: launch.sh <gpu> ..."; exit 1; }
for G in "$@"; do grep -q "\"run_id\": \"E-0091-r6-g$G\"" jobs.jsonl 2>/dev/null && { echo "lane g$G already launched"; exit 1; }; used=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || { echo "GPU $G in use ($used MiB); nothing started"; exit 1; }; done
for G in "$@"; do bash code/job.sh E-0091-r6-g$G $G dense6 "bash \$E91/code/lane6.sh $#"; done
