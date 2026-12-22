#!/bin/bash
# gs14w187s4.sh GPU "TAG TAG ..." [MAXSTEPS] : one gs14 GPU worker for step 4; each job runs blocking in container aqrl_e187 (run187s4.sh), then its
# outputs + log are copied back to the cluster E-0187 tree (out/s4, logs). Events in experiments/E-0187/jobs.jsonl.
G=$1; JOBS=$2; MS=${3:-0}; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; R=/SSD/actquant_rloop/e185/assets/E-0187
C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187; J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187/jobs.jsonl
rc_all=0; mkdir -p $C/out/s4 $C/logs
for t in $JOBS; do
  s=$(date +%s)
  echo "{\"run_id\": \"E-0187-gs14-s4_$t\", \"event\": \"started\", \"where\": \"gs14 gpu $G\", \"gpu\": \"NVIDIA L40S\", \"at\": \"$(date -Iseconds)\"}" >> $J
  $S "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && bash code/run187s4.sh $t $G $MS'"; rc=$?
  ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "cd $R && tar cf - out/s4/${t}.jsonl* out/s4/${t}_probe*.jsonl* logs/s4_${t}*.log 2>/dev/null" | tar xf - -C $C
  echo "{\"run_id\": \"E-0187-gs14-s4_$t\", \"event\": \"done\", \"where\": \"gs14 gpu $G\", \"gpu\": \"NVIDIA L40S\", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - s )), \"at\": \"$(date -Iseconds)\"}" >> $J
  echo "job $t gpu $G rc $rc"
  [ $rc = 0 ] || rc_all=$rc
done
exit $rc_all
