#!/bin/bash
# read179c.py in our container on gs14 (CPU), print and keep
F=/login2-data/leesangjun/.ssh/origin.conf; ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src E170_DM=1; python3 -u read179c.py 2>&1 | tail -12'"
