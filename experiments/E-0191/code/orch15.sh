#!/bin/bash
# orch15.sh: step 15 main jobs, at most 8 aqrl_ jobs in the pool
cd /login2-data/leesangjun/SJ/actquant/rloop; C=/SSD/actquant_rloop/work/rloop/experiments/E-0191/code
room() { while [ "$(squeue -u "$USER" -h -p RTXPro6000 -o %j | grep -c '^aqrl_')" -ge 8 ]; do sleep 10; done; }
for i in 0 1 2; do room; python3 scripts/lab.py run E-0191 --gpus 1 --hours 1 --note "step 15 state x rule at 6,144, W5S texts, part $i" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh st${i}b "bash $C/run191a15.sh $i" 2>&1 | tail -1; sleep 12; done; echo launched all
