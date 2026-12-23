#!/bin/bash
# orch16.sh: step 16 (hq_0..8), at most 7 aqrl_ jobs in the pool (one slot kept for the smoke of step 15)
cd /login2-data/leesangjun/SJ/actquant/rloop; C=/SSD/actquant_rloop/work/rloop/experiments/E-0191/code
room() { while [ "$(squeue -u "$USER" -h -p RTXPro6000 -o %j | grep -c '^aqrl_')" -ge 7 ]; do sleep 15; done; }
for i in 0 1 2 3 4 5 6 7 8; do room; python3 scripts/lab.py run E-0191 --gpus 1 --hours 0.4 --note "step 16 later handover to HX1017: hq_$i" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh hq$i "bash $C/run191z.sh ho hq_$i" 2>&1 | tail -1; sleep 12; done; echo launched all
