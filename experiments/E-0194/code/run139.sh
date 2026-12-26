#!/bin/bash
# run139.sh sCF | bdCF_KK | bdCG_KK (KK = 00 .. 06) | e35_dCF_i | e35_dCG_i : step 139 (b), joint139.py on one GPU, settings of run138.sh / E-0197 run197.sh; plan and constants from the spec -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log
#  a spec whose output is complete (log says ALL CHECKS PASS, output newer than the spec) is not run again
#  sCF = smoke: sCF, sCFc on joint139.py with every check on, their twins sCFb, sCFd on E-0197/code/joint197.py; ends in sCF SMOKE PASS / FAIL. Specs come from mk139.py smoke (host)
#  E-0194/code is NOT on PYTHONPATH
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi --query-gpu=name --format=csv,noheader
export E190_LAM=32 E190_EPS=0.2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}
run() { local j=$1 o=$O/${1#b}.jsonl p; shift; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; return 1; }
 [ ${p[1]} = HX1017 ] || return 3; export E168_PLAN=$A/E-0183/plans/HX1017.pt E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_139_${CUDA_VISIBLE_DEVICES:-0}
 "$@" --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[j107\] [^r]\|br185\] done" logs/$j.log | cut -c1-1100; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 4 | cut -c1-700; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 sCF) S="--stat-from 100000"; J115_CHK=1 run sCF python -u $C/joint139.py $S && J115_CHK=1 run sCFc python -u $C/joint139.py $S && run sCFb python -u $X/E-0197/code/joint197.py $S && run sCFd python -u $X/E-0197/code/joint197.py $S || { echo "sCF SMOKE FAIL"; rc=1; continue; }
  b=0; python3 $C/mk139.py scheck || b=1; python3 $C/mk139.py same || b=1; [ $b = 0 ] && echo "sCF SMOKE PASS" || { echo "sCF SMOKE FAIL"; rc=1; }
 ;; bdCF_0[0-6]|bdCG_0[0-6]|e35_dC[FG]_*) o=$O/${j#b}.jsonl; if [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log; then echo "$j complete, kept"; continue; fi
  s=(); case $j in e35*) s=(--stat-from 256);; esac; c=0; [ $j = bdCF_00 ] && c=1      # bdCF_00: every row checked, as PF_00
  J115_CHK=$c run $j python -u $C/joint139.py "${s[@]}" || rc=1
 ;; *) echo "unknown $j"; rc=1;; esac; done; exit $rc
