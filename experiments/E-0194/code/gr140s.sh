#!/bin/bash
# gr.sh ARM...: grade140s on gs14 (CPU), bring back results
F=/login2-data/leesangjun/.ssh/origin.conf
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src E170_DM=1; for a in $*; do python3 -u grade140s.py \$a 2>&1 | tail -4; done'"
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - E-0194/b/results/*d40a?1_*.jsonl" | tar xf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop
