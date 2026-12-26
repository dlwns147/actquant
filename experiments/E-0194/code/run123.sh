#!/bin/bash
# run123.sh s123 | bd23{D7,D8,DX,XL}_{00..06} | e35_d23ARM | d123_ARM_{i} ...: joint123.py (rule LzD: oldest block after the prompt dropped when all is at 2 bit; exact-state rows) on one GPU, otherwise run115b.sh; plan and constants from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  a spec whose output is complete (log says ALL CHECKS PASS, output newer than the spec) is not run again. E7 has no natural run (mk123.py derive E7)
#  s123 = smoke, one text, 6 rows (0 LzD and 1 LzO unreachable cap, 2 LzD small cap, 3 LzO same cap up to its end, 4 LzD with 3,300 tokens forced, 5 = 2 with the exact state), then s123b (twins on joint115b.py), s123n (exact state on dyn106.py), s123f and s123x (first tokens of row 2, of row 5 forced, then free; s123x = exact rows only); ends in s123 SMOKE PASS / FAIL
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; return 1; }
 local pl=$A/E-0194/${p[1]}.pt; case ${p[1]} in G8);; HX1017) pl=$A/E-0183/plans/HX1017.pt;; *) return 3;; esac; export E168_PLAN=$pl E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_123_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|^\[dyn106\] [^r]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 4 | cut -c1-700; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s123) python3 $C/mk123.py smoke && J115_CHK=1 run s123 python -u $C/joint123.py --stat-from 100000 && run s123b python -u $C/joint115b.py --stat-from 100000 && run s123n python -u $C/dyn106.py --stat-from 100000 && python3 $C/mk123.py prefix && J115_CHK=1 run s123f python -u $C/joint123.py --stat-from 100000 && J115_CHK=1 run s123x python -u $C/joint123.py --stat-from 100000 || { echo "s123 SMOKE FAIL"; exit 1; }
  python3 $C/mk123.py scheck || rc=1; python3 $C/mk123.py same || rc=1; [ $rc = 0 ] && echo "s123 SMOKE PASS" || echo "s123 SMOKE FAIL"
 ;; bd23E7*|e35_d23E7*) echo "$j: E7's natural text is D7's, see mk123.py derive"; rc=3
 ;; *) o=$O/${j#b}.jsonl; if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint123.py || rc=1; fi;; esac; done; exit $rc
