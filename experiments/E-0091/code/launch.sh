#!/bin/bash
# E-0091 rev 5 run (timing items -> n from timing -> rest): one detached job per GPU given, each running code/lane5.sh (shared unit queues, so the
# 8 arm units of each phase are spread over the lanes). Refuses: no prereg.lock, a GPU with >= 1 GB used, or a second launch.
#   bash code/launch.sh 5 6   (replaces the set-aside design's launch.sh)
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
[ -f prereg.lock ] || { echo "no prereg.lock"; exit 1; }
grep -q '"run_id": "E-0091-r5-g' jobs.jsonl 2>/dev/null && { echo "rev 5 run already launched"; exit 1; }
[ $# -ge 1 ] || { echo "usage: launch5.sh <gpu> [<gpu> ...]"; exit 1; }
for G in "$@"; do used=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || { echo "GPU $G in use ($used MiB); nothing started"; exit 1; }; done
for G in "$@"; do bash code/job.sh E-0091-r5-g$G $G dense "bash \$E91/code/lane5.sh $#"; done
