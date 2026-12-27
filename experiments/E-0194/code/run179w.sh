#!/bin/bash
# run179w.sh SPEC.. (through gs14b.sh GPU run179w.sh q179a60R0 q179a60P0 ..): accuracy queues of step 179 made by sched179.py specs (any driver of refill179w.py), one GPU, one after another. Plan, constants, slots, driver come from the head of the spec, KVSIGN too. Then bytes and widths against the formula at every token (mk179.py check; tables with "m": sched179.py verify)
#  smoke: s179w = sched179.py smoke's spec (16 texts, state path, 8 slots), all checks on, twice; ends 's179w SMOKE PASS'. s179f = the same texts with the GGA + PW plan of N4 at .60
#  Plan files G79*: python3 mkplan179.py (CPU, once) before the first q179??G. Outputs E-0194/b/SPEC.jsonl*, log E-0191/logs/SPEC.log; per spec 'SPEC complete' | 'SPEC FAIL'
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || { echo "E170_DM is not 1: start it through gs14b.sh"; exit 2; }; O=$A/E-0194/b; mkdir -p $O logs; nvidia-smi -L; bad=0
export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}; unset J157_CRC RF_MF RF_SAVE RF_STOP RF_STORE PKV163 PKV164 KVSIGN
pt() { case $1 in U8|A2|G79*) echo $A/E-0194/$1.pt;; DB7) echo $A/E-0189/plans/DB7.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { # SPEC OUTNAME
 local j=$1 n=$2 h; h=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(d['plan'],'ZERO' if d['cmp']=='NONE' else d['cmp'],d.get('plan2','-'),d.get('cmp2','-'),d['driver'],d['mf'])")) || return 1
 unset E194_PLANB E194_CMPB; export E168_PLAN=$(pt ${h[0]}) E191_CMP=${h[1]} E93_MF=${h[5]}; [ -f "$E168_PLAN" ] || { echo "$j: no plan file $E168_PLAN"; return 1; }; [ ${h[2]} = - ] || export E194_PLANB=$(pt ${h[2]}) E194_CMPB=${h[3]}
 export TRITON_CACHE_DIR=/tmp/triton_179_${h[4]}_${h[0]}_${CUDA_VISIBLE_DEVICES:-0}
 python -u $C/refill179w.py --driver ${h[4]} --spec specs/$j.json --out $O/$n.jsonl --stat-from 100000 > logs/$n.log 2>&1 || { tail -n 25 logs/$n.log | cut -c1-600; return 1; }
 grep "^\[w179\]\|^\[s159\] [0-9]\|^\[j149\]\|^\[j166\]\|CHECKS PASS\|^\[refill\] [0-9]" logs/$n.log | cut -c1-600; if [ ${h[4]} = joint179w ]; then python3 $C/verify179.py $j $O/$n.jsonl; else python3 $C/mk179.py check $j $O/$n.jsonl; fi; }
for j in "$@"; do case $j in s179[wf]) export J115_CHK=1 W179_ROWS=3 W179_LAYERS=0,7;; *) unset J115_CHK;; esac
 r=0; run $j $j || r=1; [ $r = 0 ] && [ $j = s179w ] && { run $j ${j}_2 && python3 $C/mk179.py same $O/$j.jsonl $O/${j}_2.jsonl || r=1; }
 case $j,$r in s179*,0) echo "$j SMOKE PASS";; s179*) echo "$j SMOKE FAIL"; bad=1;; *,0) echo "$j complete";; *) echo "$j FAIL"; bad=1;; esac; done
exit $bad
