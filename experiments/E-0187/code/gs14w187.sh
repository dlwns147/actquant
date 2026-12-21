#!/bin/bash
# gs14w187.sh GPU "TAG:PLAN TAG:PLAN ..." : one gs14 GPU worker; each job runs in container aqrl_e187 (run187.sh refuses a GPU showing >= 100 MiB),
# blocking, then its outputs + log are copied back to the cluster E-0187 tree.
G=$1; JOBS=$2; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; R=/SSD/actquant_rloop/e185/assets/E-0187
C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187
rc_all=0
for jp in $JOBS; do
  t=${jp%%:*}; pl=${jp##*:}
  $S "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && bash code/run187.sh $t $G $pl'"; rc=$?
  ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "cd $R && tar cf - out/$t.jsonl* logs/$t.log 2>/dev/null" | tar xf - -C $C
  echo "job $t plan $pl gpu $G rc $rc"
  [ $rc = 0 ] || rc_all=$rc
done
exit $rc_all
