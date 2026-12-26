#!/bin/bash
# run140h.sh s140H | bd40cH_KK | e35_d40cH (c = a b c): E-0194 step 140, arm H = E-0198/code/joint140h.py on one GPU, settings of E-0194 run140.sh -> E-0194/b/NAME.jsonl*, log E-0191/logs/SPEC.log; then mk140h.py check. A complete spec is not run again
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0198/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ ${p[1]} = HX1017 ] || return 3; export E168_PLAN=$A/E-0183/plans/HX1017.pt E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_140h_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s140H) J115_CHK=1 run $j python -u $C/joint140h.py --stat-from 100000 && python3 $C/mk140h.py check $j && python3 $C/mk140h.py same && echo "s140H SMOKE PASS" || { echo "s140H SMOKE FAIL"; rc=1; };;
 bd40[abc][HCK]_[0-9][0-9]|e35_d40[abc][HCK]|e35_d40[abc][HCK][12]) o=$O/${j#b}.jsonl
  if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint140h.py && python3 $C/mk140h.py check $j || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
