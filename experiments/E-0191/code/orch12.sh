#!/bin/bash
# orch12.sh: rerun the five handover jobs lost to the disk quota, then step 12 (LS seeds 0, 1). At most 8 aqrl_ jobs in the pool
cd /login2-data/leesangjun/SJ/actquant/rloop; C=/SSD/actquant_rloop/work/rloop/experiments/E-0191/code
room() { while [ "$(squeue -u "$USER" -h -p RTXPro6000 -o %j | grep -c '^aqrl_')" -ge 8 ]; do sleep 15; done; }
go() { room; python3 scripts/lab.py run E-0191 --gpus 1 --hours $3 --note "$4" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh $1 "bash $C/$2" 2>&1 | tail -1; sleep 12; }
for i in 6 7 14 15 16; do go ho${i}b "run191x.sh ho_$i" 0.4 "step 14 handover, rerun after the disk quota: ho_$i"; done
for k in 0 1; do go sLS_$k "run191u.sh fLS_$k:LS:HX1017" 0.8 "step 12 arm fLS_$k: DB7 law with HX1017's common speed"; done; echo launched all
