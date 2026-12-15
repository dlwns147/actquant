#!/bin/bash
# E-0128 p5 smoke: t_p4.sh <gpu> <tag> <mode> ; mode = lad:<ladjson> | st:<plantag> (static plan through the same runner, no ladder) ; 3 longest-prompt items, cap CAPS (default 1500), M 96
G=$1; TAG=$2; MODE=$3; X=/SSD/actquant_rloop/E-0128/p5; cd $X; mkdir -p test logs; export CUDA_VISIBLE_DEVICES=$G
source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton_p4t_${G}
export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
case $MODE in
  lad:*) LJ=${MODE#lad:}; LAST=$(python3 -c "import json;print(json.load(open('$LJ'))['tags'][-1])");;
  st:*) LAST=${MODE#st:}; LJ="";;
esac
SB=$(python3 -c "import json;print(json.load(open('plans/runs.json'))['$LAST']['state_bytes'])"); ST=$(python3 -c "import json;print(json.load(open('plans/runs.json'))['$LAST']['state'])")
[ -n "$LJ" ] && LA="--ladder $LJ --ladder-dir plans" || LA=""
rm -f test/${TAG}_pm.jsonl
python -u $X/code/run_p4.py --kv MIX --kvplan plans/kv_$LAST.json --state $ST --s32 plans/plan_$LAST.pt --state-bytes $SB $LA --mb ${MB:-96} --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items /SSD/actquant_rloop/E-0128/items/pilot118.json --k 0 --cap ${CAPS:-1500} --max-seqs 128 --util 0.85 --n 3 --out test --tag $TAG > logs/t_$TAG.log 2>&1; echo rc $? >> logs/t_$TAG.log
