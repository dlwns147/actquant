#!/bin/bash
# run194xf.sh KEY: step 20, free run of DB7 + extra forgetting (res194.py), specs/fD22_KEY.json -> out/f/fD22_KEY.jsonl
set -u; A=/SSD/actquant_rloop; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_194x E168_PLAN=$A/E-0189/plans/DB7.pt E93_MF=100
python -u $A/work/rloop/experiments/E-0194/code/res194.py --spec specs/fD22_$1.json --out out/f/fD22_$1.jsonl > logs/f_fD22_$1.log 2>&1 || { tail -n 15 logs/f_fD22_$1.log | cut -c1-500; exit 1; }; grep "res194\]" logs/f_fD22_$1.log | cut -c1-250; echo ok
