#!/bin/bash
# run194v2.sh NAME LAW pre|post: step 13b, spec k_LAW with the law on only before / only after the cut -> out/f/NAME.jsonl
set -u; export E191_RSR=0; cd /SSD/actquant_rloop/E-0191; C=/SSD/actquant_rloop/work/rloop/experiments; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_194v PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-} E191_LIN=$2 E194_SW=$3 E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt
S=specs/k_$2.json; export E93_MF=$(python3 -c "import json; print(len(json.load(open('$S'))['rows']))"); python -u $C/E-0194/code/lin194sw2.py --spec $S --out out/f/$1.jsonl > logs/f_$1.log 2>&1 || { tail -n 20 logs/f_$1.log | cut -c1-600; exit 1; }; grep "lin194sw\|lin191\|br190\]" logs/f_$1.log | tail -n 5 | cut -c1-250; echo ok
