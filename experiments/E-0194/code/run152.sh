#!/bin/bash
# run152.sh s152 | bd52{a,b}JL_NN | e35_d52{a,b}JL[1]: arm JL, joint152.py on one GPU, settings and output places of run145.sh; then mk152.py check. A complete spec is not run again
#  s152 = smoke, one text: s152 (joint152.py, 6 rows: JL, JS, JK at two limits), s152k (joint144.py, the same rows, JL as JK) -> s152 SMOKE PASS / FAIL
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_152_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s152) b=0; J115_CHK=1 run s152 python -u $C/joint152.py --stat-from 100000 || b=1; run s152k python -u $C/joint144.py --stat-from 100000 || b=1
  python3 $C/mk152.py check s152 s152k || b=1; python3 $C/mk152.py same || b=1; [ $b = 0 ] && echo "s152 SMOKE PASS" || { echo "s152 SMOKE FAIL"; rc=1; };;
 bd52[ab]JL_[0-9][0-9]|e35_d52[ab]JL|e35_d52[ab]JL1) o=$O/${j#b}.jsonl
  if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint152.py && python3 $C/mk152.py check $j || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
