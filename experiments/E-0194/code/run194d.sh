#!/bin/bash
# run194d.sh NAME K: step 8b, free run of plan E-0194/NAME.pt (real codec, exactly run190d.sh's settings) on specs/fNAME_K.json -> E-0191/out/f/fNAME_K.jsonl
set -u; A=/SSD/actquant_rloop; cd $A/E-0190; C=$A/work/rloop/experiments/E-0190/code; [ "$E170_DM" = 1 ] || exit 2; X=$A/E-0191; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_194d E168_PLAN=$A/E-0194/$1.pt E93_MF=100
python -u $C/br190.py --spec $X/specs/f$1_$2.json --out $X/out/f/f$1_$2.jsonl > $X/logs/f_$1_$2.log 2>&1 || { tail -n 15 $X/logs/f_$1_$2.log | cut -c1-500; exit 1; }; grep -a "done {" $X/logs/f_$1_$2.log | cut -c1-200; echo "$1 $2 ok"
