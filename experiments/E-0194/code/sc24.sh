#!/bin/bash
# sc24.sh NAME.. : score24.py on gs14 (CPU) on rows_NAME_*, results pu24_* brought back
F=/login2-data/leesangjun/.ssh/origin.conf
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1; python3 -u /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/score24.py $* 2>&1 | grep changed'"
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - E-0194/b/results/pu24_*" | tar xf - --skip-old-files -C /data-store1/leesangjun/SSD/SJ/actquant_rloop
