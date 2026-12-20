#!/bin/bash
# ledgers177.sh GPU : engine ledger (E-0173 ledger170.py, own arrays) of the five plans, nearest codec; output logs/ledger_<plan>.json
G=$1; P=/SSD/actquant_rloop/E-0177; cd $P; source /SSD/actquant_rloop/E-0173/code/env170_nearest.sh
for p in G7 DB7 plan_STEP579 plan_DP579 plan_DP1091; do CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=$P/triton_led python3 -u /SSD/actquant_rloop/E-0173/code/ledger170.py $P/plans/$p.pt $P/logs/ledger_$p.json > $P/logs/ledger_$p.log 2>&1; echo "$p rc $?" >> $P/logs/ledgers.done; done
