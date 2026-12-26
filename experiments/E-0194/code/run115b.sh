#!/bin/bash
# run115.sh s115 | bd15{GS,GL,CS,CL,HS,HL}_{00..} | e35_d15ARM | d115_ARM_{i} ...: joint115b.py (signed 2-bit KV code) on one GPU, settings of run114k.sh; plan and constants from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  s115 = smoke, one text, 6 rows (0 LzO unreachable cap, 1 SPs, 2 LzO small cap, 3 LzO and 4 SPs with 3,300 tokens forced, 5 = 2), then s115h (the same rows on joint114.py) and s115f (first tokens of rows 1 and 2 forced, then free); ends in s115 SMOKE PASS / FAIL
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; return 1; }
 local pl=$A/E-0194/${p[1]}.pt; case ${p[1]} in G8|I7);; HX1017) pl=$A/E-0183/plans/HX1017.pt;; *) return 3;; esac; export E168_PLAN=$pl E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_115b_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 4 | cut -c1-700; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s115) python3 $C/mk115b.py smoke && J115_CHK=1 run s115 python -u $C/joint115b.py --stat-from 100000 && run s115h python -u $C/joint114.py --stat-from 100000 && python3 $C/mk115b.py prefix && J115_CHK=1 run s115f python -u $C/joint115b.py --stat-from 100000 || { echo "s115 SMOKE FAIL"; exit 1; }
  python3 $C/mk115b.py scheck || rc=1; python3 $C/mk115b.py same || rc=1; [ $rc = 0 ] && echo "s115 SMOKE PASS" || echo "s115 SMOKE FAIL"
 ;; *) run $j python -u $C/joint115b.py || rc=1;; esac; done; exit $rc
