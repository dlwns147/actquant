#!/bin/bash
# run139u.sh s139u | s139us | bd39FA_{00..07} | bd39FC_{00..07} | bd39FH_{00..06} | e35_d39{FA,FC,FH}: step 139 (c), rule LzU, one GPU, settings of run134.sh / run138.sh; plans and constants from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  FA (E32), FC (DB7): joint139u.py; FH (HX1017, signed KV code): joint139us.py. A spec whose output is complete is not run again
#  s139u  = smoke, one text, 6 rows (0 LzU unreachable cap, 1 and 5 LzU small cap through both switches, 2 / 3 LzO far / small cap, 4 LzU a larger cap), then s139ua (plain cmp191.py on plan U8), s139ub (joint134.py, plan E32); needed before FA and FC
#  s139us = the same for the signed KV code and HX1017, then s139ua (kept if there) and s139uc (joint123.py); needed before FH. Both end in SMOKE PASS / FAIL
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0
pt() { case $1 in U8|E32) echo $A/E-0194/$1.pt;; DB7) echo $A/E-0189/plans/DB7.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_139u_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|^\[two139u\]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j ok"; } || { grep "^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
smoke() { local s=$1 d=$2 o=$3 r=$4 k=$5 b=0; J107_CHK=1 J115_CHK=1 run $s python -u $C/$d --stat-from 100000 || b=1
 [ -s $O/s139ua.jsonl.info.json ] && [ $O/s139ua.jsonl.info.json -nt specs/s139ua.json ] || run s139ua python -u $X/E-0191/code/cmp191.py --stat-from 100000 || b=1; run $o python -u $C/$r --stat-from 100000 || b=1
 python3 $C/mk139u.py check $s || b=1; python3 $C/mk139u.py $k || b=1; [ $b = 0 ] && echo "$s SMOKE PASS" || { echo "$s SMOKE FAIL"; rc=1; }; }
for j in "$@"; do case $j in
 s139u) smoke s139u joint139u.py s139ub joint134.py same;; s139us) smoke s139us joint139us.py s139uc joint123.py sames;;
 bd39F[ACH]_0?|e35_d39F[ACH]) o=$O/${j#b}.jsonl; d=joint139u.py; case $j in *FH*) d=joint139us.py;; esac
  if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/$d && python3 $C/mk139u.py check $j || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
