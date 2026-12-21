#!/bin/bash
# gs14w187s2.sh GPU "TAG:ARM TAG:ARM ..." : one gs14 GPU worker; each job runs in container aqrl_e187 (run187s2.sh refuses a GPU showing >= 100 MiB),
# blocking, then its outputs + log are copied back to the cluster E-0187 tree.
G=$1; JOBS=$2; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; R=/SSD/actquant_rloop/e185/assets/E-0187
C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187; J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187/jobs.jsonl
rc_all=0
for ja in $JOBS; do
  t=${ja%%:*}; a=${ja##*:}; s=$(date +%s)
  echo "{\"run_id\": \"E-0187-gs14-s2_${a}_$t\", \"event\": \"started\", \"where\": \"gs14 gpu $G\", \"gpu\": \"NVIDIA L40S\", \"at\": \"$(date -Iseconds)\"}" >> $J
  $S "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && bash code/run187s2.sh $t $a $G'"; rc=$?
  mkdir -p $C/out/s2; ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "cd $R && tar cf - out/s2/${a}_$t.jsonl* logs/s2_${a}_$t.log 2>/dev/null" | tar xf - -C $C
  echo "{\"run_id\": \"E-0187-gs14-s2_${a}_$t\", \"event\": \"done\", \"where\": \"gs14 gpu $G\", \"gpu\": \"NVIDIA L40S\", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - s )), \"at\": \"$(date -Iseconds)\"}" >> $J
  [ $rc = 0 ] || rc_all=$rc
done
exit $rc_all
