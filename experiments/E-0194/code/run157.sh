#!/bin/bash
# run157.sh s157 | j157_{0,1,2,3} ...: step 157a, joint157.py on one GPU, settings and output places of run153.sh -> E-0194/b/NAME.jsonl{,.r157.npz,.j107.npz}, log E-0191/logs/NAME.log; then mk157.py check. A complete spec is not run again
#  s157 = smoke: s157 (joint157.py, all checks on), s157k / i / l / s / c (joint144, joint148, joint152, joint138, ref144 as they are, same rows), then mk157.py check + same -> s157 SMOKE PASS / FAIL. A complete part of the smoke is kept too
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/$1.jsonl p; shift; [ $o.r157.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log && { echo "$j complete, kept"; return 0; }
 p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_157_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 python -u $C/joint157.py "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[r157\]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[r157\]\|^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s157) b=0; export J157_CRC=1; J115_CHK=1 run s157 || b=1; run s157k --as joint144.py || b=1; run s157i --as joint148.py || b=1; run s157l --as joint152.py || b=1; run s157s --as joint138.py || b=1; run s157c --as ref144.py || b=1; unset J157_CRC
  python3 $C/mk157.py check s157 || b=1; python3 $C/mk157.py same || b=1; [ $b = 0 ] && echo "s157 SMOKE PASS" || { echo "s157 SMOKE FAIL"; rc=1; };;
 j157_[0-3]) run $j && python3 $C/mk157.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
