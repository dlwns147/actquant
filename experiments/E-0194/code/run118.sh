#!/bin/bash
# run118.sh t118_PLAN: = run114.sh on dyn106.py (state exact until meta.sw, then the plan)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
for j in "$@"; do o=$O/$j.jsonl; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { rc=1; continue; }
 case ${p[1]} in HX1017) pl=$A/E-0183/plans/HX1017.pt;; DB7) pl=$A/E-0189/plans/DB7.pt;; *) pl=$A/E-0194/${p[1]}.pt;; esac; [ -f $pl ] || { echo "$j FAIL: no plan $pl"; rc=1; continue; }
 export E168_PLAN=$pl E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_118_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 python -u $X/E-0194/code/dyn106.py --stat-from 100000 --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[dyn106\] [^r]\|br185\] done" logs/$j.log | cut -c1-500; echo "$j ok"; } || { tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; rc=1; }; done; exit $rc
