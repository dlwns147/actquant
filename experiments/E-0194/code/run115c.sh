#!/bin/bash
# run115c.sh s115c | bd15AP_{00..06} | e35_d15AP | d115_AP_{i} ...: joint115c.py (rule SPl: last L layers 3 bit, the others signed 2 bit) on one GPU, otherwise run115b.sh; plan and constants from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  s115c = smoke, one text, 6 rows (0 SPl L=0, 1 SPl L=8, 2 SPl L=1, 3 SPl L=3 with 3,300 tokens forced, 4 SPs, 5 LzO unreachable cap), then s115cb (their twins on joint115b.py) and s115cf (first tokens of rows 2 and 3 forced, then free); ends in s115c SMOKE PASS / FAIL
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ "${p[1]}" = HX1017 ] || return 3; export E168_PLAN=$A/E-0183/plans/HX1017.pt E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_115c_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 4 | cut -c1-700; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s115c) python3 $C/mk115c.py smoke && J115_CHK=1 run s115c python -u $C/joint115c.py --stat-from 100000 && run s115cb python -u $C/joint115b.py --stat-from 100000 && python3 $C/mk115c.py prefix && J115_CHK=1 run s115cf python -u $C/joint115c.py --stat-from 100000 || { echo "s115c SMOKE FAIL"; exit 1; }
  python3 $C/mk115c.py scheck || rc=1; python3 $C/mk115c.py same || rc=1; [ $rc = 0 ] && echo "s115c SMOKE PASS" || echo "s115c SMOKE FAIL"
 ;; *) run $j python -u $C/joint115c.py || rc=1;; esac; done; exit $rc
