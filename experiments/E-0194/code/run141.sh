#!/bin/bash
# run141.sh s141 | j141S_{0,1,2} | j141F_{0,1,2} | j141N_{0,1} ...: step 141, joint141.py on one GPU, settings of run139u.sh -> E-0194/b/NAME.jsonl.r141.npz, log E-0191/logs/NAME.log. s141 = smoke, then plain cmp191.py on the same batch (s141u: plan U8, s141p: plan S141S), then chk141.py; ends in SMOKE PASS / FAIL
#  E-0194/code is NOT on PYTHONPATH. A spec whose output is complete is not run again
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0
run() { local j=$1 o=$O/$1.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$A/E-0194/${p[1]}.pt E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_141_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$A/E-0194/${p[3]}.pt E194_CMPB=${p[4]}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[r141\]\|^\[j107\] [^r]\|^\[two139u\]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j ok"; } || { grep "^\[r141\]\|^\[j107\] [^r]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s141) b=0; J115_CHK=1 run s141 python -u $C/joint141.py --stat-from 100000 || b=1; for q in s141u s141p; do run $q python -u $X/E-0191/code/cmp191.py --stat-from 100000 || b=1; done
  python3 $C/chk141.py $O || b=1; [ $b = 0 ] && echo "s141 SMOKE PASS" || { echo "s141 SMOKE FAIL"; rc=1; };;
 j141[SF]_[012]|j141N_[01]) o=$O/$j.jsonl; if [ $o.r141.npz -nt specs/$j.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint141.py || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
