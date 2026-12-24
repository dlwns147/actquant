#!/bin/bash
# run194xg.sh KEY: step 20, free run of ARM_KEY = D22c_0a ...: DB7 + extra forgetting (res194.py), specs/fKEY.json -> out/f/fKEY.jsonl
set -u; A=/SSD/actquant_rloop; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_194x E168_PLAN=$A/E-0189/plans/DB7.pt E93_MF=100
python -u $A/work/rloop/experiments/E-0194/code/res194.py --spec specs/f$1.json --out out/f/f$1.jsonl > logs/f_f$1.log 2>&1 || { tail -n 15 logs/f_f$1.log | cut -c1-500; exit 1; }; grep "res194\]" logs/f_f$1.log | cut -c1-250; echo ok
