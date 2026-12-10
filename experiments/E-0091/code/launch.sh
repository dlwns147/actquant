#!/bin/bash
# E-0091 rev 5 run (timing items -> n from timing (plan5.py) -> rest): one detached job per GPU, each running code/lane5.sh (shared unit
# queues, so the 8 arm units of each phase are spread over the lanes). Refuses without prereg.lock or on a second launch.
#   bash code/launch.sh 5 6:E-0089-B-g6
# A plain GPU id must be empty (< 1 GB) now. "<gpu>:<run_id>" = a GPU assigned after another job ends: the lane first waits (<= 3 h) for that
# run_id's end line in its experiment's jobs.jsonl AND the GPU < 1 GB used, then starts (the same wait E-0090 used).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
[ -f prereg.lock ] || { echo "no prereg.lock"; exit 1; }
grep -q '"run_id": "E-0091-r5-g' jobs.jsonl 2>/dev/null && { echo "rev 5 run already launched"; exit 1; }
[ $# -ge 1 ] || { echo "usage: launch.sh <gpu>[:<run_id to wait for>] ..."; exit 1; }
for A in "$@"; do G=${A%%:*}; [ "$A" != "$G" ] && continue
  used=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || { echo "GPU $G in use ($used MiB); nothing started"; exit 1; }; done
for A in "$@"; do
  G=${A%%:*}; W=""
  if [ "$A" != "$G" ]; then
    RW=${A#*:}; EJ=/SSD/actquant_rloop/work/rloop/experiments/${RW:0:6}/jobs.jsonl
    W="for i in \$(seq 180); do grep -q '\"run_id\": \"$RW\", \"event\": \"end\"' $EJ && [ \$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1000 ] && break; sleep 60; done; [ \$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1000 ] || { echo 'GPU $G not free after 3 h'; exit 3; }; echo \"GPU $G free \$(date -u +%T)\"; "
  fi
  bash code/job.sh E-0091-r5-g$G $G dense "${W}bash \$E91/code/lane5.sh $#"
done
