#!/bin/bash
# run182.sh s182 | f182_00 .. (through gs14b.sh GPU run182.sh f182_00 ..): step 182, whole paths on fresh fixed texts, one GPU, one spec after another. Settings, plans, constants, places = run179w.sh's run() for arm Q (joint179w); driver refill182.py (+ tap182.py), checks mk182.py. A complete spec is not run again
#  s182 = smoke: 2 texts x 9 rows to 1,536 new tokens under small caps, all checks on -> 's182b SMOKE PASS' (s182 = r2866, before chk182.py; same rows). Output E-0194/b/SPEC.jsonl*, log E-0191/logs/SPEC.log; per spec 'SPEC complete' | 'SPEC FAIL'
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || { echo "E170_DM is not 1: start it through gs14b.sh"; exit 2; }; O=$A/E-0194/b; mkdir -p $O logs; nvidia-smi -L; bad=0
export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}; unset J157_CRC RF_MF RF_SAVE RF_STOP RF_STORE PKV163 PKV164 KVSIGN
for j in "$@"; do case $j in s182|s182b) export J115_CHK=1 W179_ROWS=5 W179_LAYERS=0,7;; f182_[0-9][0-9]) unset J115_CHK;; *) echo "$j unknown"; bad=1; continue;; esac
 o=$O/$j.jsonl; [ $o.r157.npz -nt specs/$j.json ] && grep -q "^$j complete" logs/$j.log 2>/dev/null && { echo "$j complete, kept"; continue; }
 h=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(d['plan'],d['cmp'],d['plan2'],d['cmp2'],d['driver'],d['mf'])")) || { echo "$j FAIL: no spec"; bad=1; continue; }
 export E168_PLAN=$A/E-0194/${h[0]}.pt E191_CMP=${h[1]} E194_PLANB=$A/E-0194/${h[2]}.pt E194_CMPB=${h[3]} E93_MF=${h[5]} TRITON_CACHE_DIR=/tmp/triton_179_${h[4]}_${h[0]}_${CUDA_VISIBLE_DEVICES:-0}
 if python -u $C/refill182.py --driver ${h[4]} --spec specs/$j.json --out $o > logs/$j.log 2>&1; then
  grep "^\[r157\]\|^\[w179\] [KVSm]\|^\[s159\] [0-9]\|^\[j149\]\|^\[chk182\]\|CHECKS PASS\|^\[refill\] [0-9]" logs/$j.log | cut -c1-900
  if python3 $C/mk182.py check $j; then echo "$j complete" >> logs/$j.log; [[ $j = s182* ]] && echo "$j SMOKE PASS" || echo "$j complete"; else echo "$j FAIL: check"; bad=1; fi
 else grep "FAIL\|Error\|^\[chk182\]" logs/$j.log | tail -n 45 | cut -c1-900; tail -n 25 logs/$j.log | cut -c1-600; echo "$j FAIL"; bad=1; fi; done
exit $bad
