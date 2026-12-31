#!/bin/bash
# chk368.sh GPU (host): chk368.py on one gs14 card beside a run that leaves 10 GB
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1; cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code; python3 chk368.py cuda'"
