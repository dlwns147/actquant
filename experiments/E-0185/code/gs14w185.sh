#!/bin/bash
# gs14w185.sh GPU "TAG:MF TAG:MF ...": one gs14 GPU worker. Runs each job in container aqrl_e185 (run185.sh refuses a GPU showing >= 100 MiB),
# blocking, then copies that job's outputs + log back to the cluster E-0185 tree (outputs live on gs14 local /SSD during the run).
G=$1; JOBS=$2; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; R=/SSD/actquant_rloop/e185/assets/E-0185
C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0185; J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0185/jobs.jsonl
rc_all=0
for jm in $JOBS; do
  t=${jm%%:*}; m=${jm##*:}; s=$(date +%s)
  echo "{\"run_id\": \"E-0185-gs14-$t\", \"event\": \"started\", \"where\": \"gs14 gpu $G\", \"gpu\": \"NVIDIA L40S\", \"at\": \"$(date -Iseconds)\"}" >> $J
  $S "docker exec aqrl_e185 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0185 && bash code/run185.sh $t $G specs/$t.json $m ${BRARGS---no-graph}'"; rc=$?
  ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "cd $R && tar cf - out/$t.jsonl* logs/$t.log 2>/dev/null" | tar xf - -C $C
  echo "{\"run_id\": \"E-0185-gs14-$t\", \"event\": \"done\", \"where\": \"gs14 gpu $G\", \"gpu\": \"NVIDIA L40S\", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - s )), \"at\": \"$(date -Iseconds)\"}" >> $J
  [ $rc = 0 ] || rc_all=$rc
done
exit $rc_all
