#!/bin/bash
# run138.sh s138J | s138P | bd38J_KK | bd38P_KK, KK = 02 07 08 09 12 13 (whole, 48 GB) and 00a 00b 01a .. 11b (halves of 00 01 03 04 05 06 10 11, 44 GB): step 138, arms J (joint) and P (PM-KVQ) = joint138.py on one GPU, settings of run123.sh; plan and constants from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  a spec whose output is complete (log says ALL CHECKS PASS, output newer than the spec) is not run again
#  s138J = smoke, one text, 6 rows (0 J unreachable cap, 1 J small cap through every stage, 2 / 3 arm D's rule far / small cap, 4 J a larger cap, 5 = 1), then s138Jb (rows 2, 3 on joint123.py), s138Jn (dyn106.py, FP16 state, never switched)
#  s138P = smoke, the same text, 6 rows of PM-KVQ (0 16 bit throughout, 1 and 5 through 16 > 8 > 4 > 2, 2 with the last layer ending at 4 bit, 3 the real horizon, 4 another horizon); both end in SMOKE PASS / FAIL. Specs come from mk138b.py smoke (host)
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ ${p[1]} = HX1017 ] || return 3; export E168_PLAN=$A/E-0183/plans/HX1017.pt E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_138_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|^\[dyn106\] [^r]\|br185\] done" logs/$j.log | cut -c1-1100; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 4 | cut -c1-700; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s138J) J115_CHK=1 run s138J python -u $C/joint138.py --stat-from 100000 && run s138Jb python -u $C/joint123.py --stat-from 100000 && run s138Jn python -u $C/dyn106.py --stat-from 100000 || { echo "s138J SMOKE FAIL"; rc=1; continue; }
  b=0; python3 $C/mk138b.py check s138J || b=1; python3 $C/mk138b.py same || b=1; [ $b = 0 ] && echo "s138J SMOKE PASS" || { echo "s138J SMOKE FAIL"; rc=1; }
 ;; s138P) J115_CHK=1 run s138P python -u $C/joint138.py --stat-from 100000 || { echo "s138P SMOKE FAIL"; rc=1; continue; }
  b=0; python3 $C/mk138b.py check s138P || b=1; python3 $C/mk138b.py samep || b=1; [ $b = 0 ] && echo "s138P SMOKE PASS" || { echo "s138P SMOKE FAIL"; rc=1; }
 ;; *) o=$O/${j#b}.jsonl; if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; else run $j python -u $C/joint138.py || rc=1; fi;; esac; done; exit $rc
