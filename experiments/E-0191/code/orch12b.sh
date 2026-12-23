#!/bin/bash
# orch12b.sh: second rerun after the quota: handover jobs 8-16, step 12 (LS), outputs on the project disk. At most 8 aqrl_ jobs in the pool
cd /login2-data/leesangjun/SJ/actquant/rloop; C=/SSD/actquant_rloop/work/rloop/experiments/E-0191/code
room() { while [ "$(squeue -u "$USER" -h -p RTXPro6000 -o %j | grep -c '^aqrl_')" -ge 8 ]; do sleep 15; done; }
go() { room; python3 scripts/lab.py run E-0191 --gpus 1 --hours $3 --note "$4" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh $1 "bash $C/run191z.sh $2" 2>&1 | tail -1; sleep 12; }
for i in 8 9 10 11 12 13 14 15 16; do go ho${i}c "ho ho_$i" 0.4 "step 14 handover, outputs on the project disk: ho_$i"; done
for k in 0 1; do go sLS_${k}c "law fLS_$k:LS:HX1017" 0.8 "step 12 arm fLS_$k: DB7 law with HX1017's common speed"; done; echo launched all
