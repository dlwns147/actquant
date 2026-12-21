#!/bin/bash
# gs14w188.sh GPU "TAG:MF TAG:MF ..."   (br188 specs/TAG.json)   or   gs14w188.sh GPU cmd TAG "python ..."
# one gs14 GPU worker in container aqrl_e188 (run188.sh refuses a GPU showing >= 100 MiB), blocking; copies outputs + log back to the cluster
# assets /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0188 (out/, cal/ small files, logs/) after each job.
G=$1; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; R=/SSD/actquant_rloop/e185/assets/E-0188
C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0188; J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0188/jobs.jsonl; mkdir -p $C
ev() { echo "{\"run_id\": \"E-0188-gs14-$1\", \"event\": \"$2\", \"where\": \"gs14 gpu $G\", \"gpu\": \"NVIDIA L40S\"$3, \"at\": \"$(date -Iseconds)\"}" >> $J; }
back() { $S "cd $R && tar cf - out/$1.jsonl* logs/$1.log cal/*.json cal/lor_*.pt 2>/dev/null" | tar xf - -C $C; }
if [ "$2" = cmd ]; then
  t=$3; s=$(date +%s); ev $t started ""
  $S "docker exec aqrl_e188 bash /SSD/actquant_rloop/E-0188/code/run188.sh cmd $t $G '$4'"; rc=$?
  back $t; ev $t done ", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - s ))"; exit $rc
fi
rc_all=0
for jm in $2; do
  t=${jm%%:*}; m=${jm##*:}; s=$(date +%s); ev $t started ""
  $S "docker exec aqrl_e188 bash /SSD/actquant_rloop/E-0188/code/run188.sh $t $G specs/$t.json $m"; rc=$?
  back $t; ev $t done ", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - s ))"
  [ $rc = 0 ] || rc_all=$rc
done
exit $rc_all
