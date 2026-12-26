#!/bin/bash
# run144.sh s144 | bd44{a,b}J{S,K}_NN | e35_d44{a,b}J{S,K}[1]: step 144, joint144.py on one GPU, settings and output places of run142.sh -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log; then mk144.py check. A complete spec is not run again
#  s144 = smoke, one text: s144 (joint144.py, 6 rows: JS without limit, JS and JK forced, arm H twice), s144r (ref144.py), s144h (joint140h.py) -> s144 SMOKE PASS / FAIL
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_144_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s144) b=0; J115_CHK=1 run s144 python -u $C/joint144.py --stat-from 100000 || b=1; run s144r python -u $C/ref144.py --stat-from 100000 || b=1; run s144h python -u $X/E-0198/code/joint140h.py --stat-from 100000 || b=1
  python3 $C/mk144.py check s144 s144r s144h || b=1; python3 $C/mk144.py same || b=1; [ $b = 0 ] && echo "s144 SMOKE PASS" || { echo "s144 SMOKE FAIL"; rc=1; };;
 bd44[ab]J[SK]_[0-9][0-9]|e35_d44[ab]J[SK]|e35_d44[ab]J[SK]1) o=$O/${j#b}.jsonl
  if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint144.py && python3 $C/mk144.py check $j || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
