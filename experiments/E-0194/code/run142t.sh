#!/bin/bash
# run142.sh s142 | bd42S8_{00..06} | e35_d42S8: step 142, joint142.py on one GPU; settings and output places of run138.sh / run139u.sh -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log. A complete spec is not run again
#  s142 = smoke of arm S8L, one text a run of 6 rows: s142 (joint142.py, U8 + U8h), s142a (U8 + U8u), s142c (HX1017 + HX1017_u2), s142b (joint139us.py, reference); law of one write on 16 texts, brn12_191.py: s142lh (HX1017 + HX1017_u2), s142lu (U8 + U8u), s142lw (U8 + U8h); then mk142.py check, same, law -> s142 SMOKE PASS / FAIL
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0
pt() { case $1 in U8|E32) echo $A/E-0194/$1.pt;; DB7) echo $A/E-0189/plans/DB7.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'))")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_142_${p[1]}_${p[3]}_${CUDA_VISIBLE_DEVICES:-0}; [ -n "$E168_PLAN" ] || return 3; unset E194_PLANB E194_CMPB; [ ${p[3]} = - ] || export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|^\[two139u\]\|^\[j142\]\|^\[brn11\]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j ok"; } || { grep "^\[j107\]\|^\[two139u\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
smoke() { local b=0 k; J115_CHK=1 run s142 python -u $C/joint142.py --stat-from 100000 || b=1
 for k in a c; do run s142$k python -u $C/joint142.py --stat-from 100000 || b=1; done; run s142b python -u $C/joint139us.py --stat-from 100000 || b=1
 for k in h u w; do E191_EVERY=8 run s142l$k python -u $X/E-0191/code/brn12_191.py || b=1; done
 python3 $C/mk142.py check s142 s142a s142c || b=1; python3 $C/mk142.py same || b=1; python3 $C/mk142.py law || b=1; [ $b = 0 ] && echo "s142 SMOKE PASS" || { echo "s142 SMOKE FAIL"; rc=1; }; }
for j in "$@"; do case $j in
 s142) smoke;;
 bd42[ST]8_0[0-6]|e35_d42[ST]8) o=$O/${j#b}.jsonl
  if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint142.py && python3 $C/mk142.py check $j || rc=1; fi;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
