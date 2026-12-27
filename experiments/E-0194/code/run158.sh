#!/bin/bash
# run158.sh s158 | NAME ...: step 158, schedule tables, joint158.py on one GPU, settings and output places of run157.sh -> E-0194/b/NAME.jsonl{,.r157.npz,.j107.npz,.s158.npz}, log E-0191/logs/NAME.log; then mk158.py check. A complete spec is not run again
#  s158 = smoke: s158 (joint158.py, all checks on) + s158o (joint157.py, unchanged driver and kernels, same rows with its own JK / JL / JS), then mk158.py check + same -> s158 SMOKE PASS / FAIL
#  any other NAME: a spec of Tab rows (mk158.py); J157_CRC=1 and J115_CHK=1 from outside switch the crc records and the checks on
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/$1.jsonl p D=$2; shift 2; [ $o.r157.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log && { echo "$j complete, kept"; return 0; }
 p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_158_${D%.py}_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 python -u $C/$D "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[r157\]\|^\[s158\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[r157\]\|^\[s158\]\|^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s158) b=0; export J157_CRC=1; J115_CHK=1 run s158 joint158.py || b=1; run s158o joint157.py || b=1; unset J157_CRC
  python3 $C/mk158.py check s158 || b=1; python3 $C/mk158.py same || b=1; [ $b = 0 ] && echo "s158 SMOKE PASS" || { echo "s158 SMOKE FAIL"; rc=1; };;
 [a-z]*158*) run $j joint158.py && python3 $C/mk158.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
