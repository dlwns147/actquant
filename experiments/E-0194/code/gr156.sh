#!/bin/bash
# gr156.sh W ARM...: W = end | grade, ARM = cJA | cKr; mk156.py on gs14 (container aqrl_e187, CPU), end-rule specs and results come back
F=/login2-data/leesangjun/.ssh/origin.conf; W=$1; shift
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src E170_DM=1; for a in $*; do python3 -u mk156.py $W \$a 2>&1 | tail -4; done'"
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - \$(ls E-0191/specs/e35_d56*.json E-0194/b/results/*d56*.jsonl 2>/dev/null)" | tar xf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop
