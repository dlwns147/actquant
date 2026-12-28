#!/bin/bash
# gs14lev.sh GPU REC-ID OUT: level240.py on one gs14 card (container aqrl_e187, ours)
F=/login2-data/leesangjun/.ssh/origin.conf; cd "$(dirname "$0")"; T=/SSD/actquant_rloop/e185/rloop/experiments/E-0194/code; ssh -F $F gs02-gs14 "cat > $T/level240.py" < level240.py
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'A=/SSD/actquant_rloop; X=\$A/work/rloop/experiments; C=\$X/E-0194/code; cd \$X/E-0098 && source code/env.sh; cd \$A/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=\$C:\$X/E-0191/code:\$X/E-0190/code:\$X/E-0187/code; python -u \$C/level240.py \$A/E-0194/rec200/rec_cal_01.jsonl.rec_$2_R0.pt \$C/$3.npz'" || exit 1
ssh -n -F $F gs02-gs14 "cat $T/$3.npz" > ../$3.npz
