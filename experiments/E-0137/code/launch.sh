#!/bin/bash
# E-0137 stage-1 launch (run from rloop root; NOT before the pre-launch check). 8 jobs = {D93,G93} x {seeds 0,1 | 2,3} x {item half a | b}, 240 items, cap 16384, --mb 0.
# One worker per free GPU among 0 1 2 5 7 4 (assigned; each must be at < 300 MiB right now, never 3, 6); workers take unclaimed tags in order (claims137/), so 8 jobs spread over the free GPUs.
P=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0137; SSHC="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; E=/SSD/actquant_rloop/E-0137
TAGS="D93s01a G93s01a D93s23a G93s23a D93s01b G93s01b D93s23b G93s23b"; REV=$(cd $P && git rev-parse --short HEAD); n=0
for g in 0 1 2 5 7 4; do
  U=$($SSHC "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits" | tr -d ' ')
  [ "$U" -lt 300 ] || { echo "GPU $g busy ($U MiB): skipped"; continue; }
  n=$((n+1)); ETA=$(date -d '+4 hours' +%Y-%m-%dT%H:%M)
  echo "{\"run_id\": \"E-0137-w$g\", \"where\": \"gs15:$g\", \"gpus\": 1, \"gpu_ids\": \"$g\", \"gpu_type\": \"RTX PRO 6000\", \"log\": \"$E/w$g.log\", \"end_file\": \"$E/w$g.log\", \"cmd\": \"e137acc.sh $g $TAGS\", \"code_rev\": \"$REV\", \"status\": \"running\", \"host\": \"gs15\", \"eta\": \"$ETA\"}" >> $P/jobs.jsonl
  $SSHC "docker exec -d aqrl_main bash -c 'echo START \$(date +%s) \$(hostname) GPUS=$g > $E/w$g.log; bash $E/code/e137acc.sh $g $TAGS >> $E/w$g.log 2>&1; rc=\$?; echo EXIT \$rc \$(date +%s) >> $E/w$g.log'"
  echo "{\"run_id\": \"E-0137-w$g\", \"event\": \"submitted\", \"job_id\": \"docker-exec-gpu$g\"}" >> $P/jobs.jsonl
done
echo "workers launched: $n"; [ $n -ge 1 ]
