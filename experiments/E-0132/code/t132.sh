#!/bin/bash
# smoke: t132.sh <gpu> <tag> <mode: ls:<L*> | s20 | fp32>  (3 longest-prompt items, cap 1500, M=96)
G=$1; TAG=$2; MODE=$3; X=/SSD/actquant_rloop/E-0132; cd $X; mkdir -p test logs; export CUDA_VISIBLE_DEVICES=$G
source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton132t_${G}
export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
case $MODE in ls:*) export E132_LS=${MODE#ls:} E125_FQ=1; A=(--state S20 --s32 /SSD/actquant_rloop/E-0121/plans/plan_S20.pt);; s20) export E125_FQ=1; A=(--state S20 --s32 /SSD/actquant_rloop/E-0121/plans/plan_S20.pt);; fp32) A=(--state fp32);; esac
rm -f test/${TAG}_pm.jsonl
python -u $X/code/run125.py --kv K3 "${A[@]}" --mb 96 --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items/pilot118.json --k 0 --cap 1500 --max-seqs 128 --util 0.85 --n 3 --out test --tag $TAG > logs/t_$TAG.log 2>&1; echo rc $? >> logs/t_$TAG.log
