#!/bin/bash
# gr161.sh W ARM...: W = end | grade (ARM bG, bL; whole parts and halves alike, needs both arms complete: as161.py mk159 split); as161.py on gs14 (container aqrl_e187, CPU), end-rule specs and results come back
F=/login2-data/leesangjun/.ssh/origin.conf; W=$1; shift
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src E170_DM=1; for a in $*; do python3 -u as161.py mk159 $W \$a 2>&1 | tail -4; done'"
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - \$(ls E-0191/specs/e35_d61*.json E-0194/b/results/*d61b*.jsonl 2>/dev/null)" | tar xf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop
