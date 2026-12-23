#!/bin/bash
# submit_free.sh: submits the free runs of step 2 still missing, up to 8 aqrl_ jobs on the queue
cd /login2-data/leesangjun/SJ/actquant/rloop; O=experiments/E-0191/calls/c_out
for k in 0 1; do for x in ${ARMS:-W5S_ou HX1017_ou}; do n=u_free_${x}_$k
  [ -f $O/${x}_$k.jsonl.info.json ] && continue; q=$(squeue -h -u $USER -o %j); grep -q "$n$" <<< "$q" && continue; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, $n waits"; continue; }
  python3 scripts/lab.py run E-0192 --gpus 1 --hours 0.8 --note "step 2 free $x seed set $k" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh $n "bash /SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191c17.sh free $x $k" 2>&1 | tail -1
  for i in 1 2 3 4 5 6 7 8; do squeue -h -u $USER -o %j | grep -q "$n$" && break; sleep 2; done
done; done
