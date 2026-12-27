#!/bin/bash
# run179k.sh unit179k | s179kj s179kp s179kf s179ku (s179ks) | v179k_200 v179k_100 v179k_50 | q179b60R0 .. (through gs14b.sh GPU run179k.sh ..): packed KV store (pkv179k.py, attn179k.py, refill179k.py), one GPU, one after another, inside the container
#  unit179k      gpu179k.py, no model; first start builds the kernel (about 2 min) -> 'gpu179k PASS'
#  s179kA        smoke of arm A (j ours, p PM-KVQ): the 16 smoke texts, tokens of the BF16 run b/s179A.jsonl given (f: joint179f, its BF16 run is made first when missing); all checks on (ref179 token by token, attention against dense, ledger = store); mk179.py check; mk179k.py agree -> 's179kA SMOKE PASS'
#  v179k_N[_ARM] speed: spec q179b60R0 (N8, .60, 200 rows; or q179b60ARM0) in N slots; 200 runs to its end, fewer slots stop after V179_STEPS steps (4000). Prints tokens/s by the minute and the memory line. Output b/v179k_N*.jsonl is a whole run only at 200
#  w179k_N[_ARM] where a step's time goes: as v179k, profile at step V179_PROF (1500), about 5 min; tables in logs/w179k_N.log
#  any other     an accuracy spec as in run179w.sh, output NAME_pk.jsonl; slots from RF_SLOTS or the spec
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || { echo "E170_DM is not 1: start it through gs14b.sh"; exit 2; }; O=$A/E-0194/b; mkdir -p $O logs; nvidia-smi -L; bad=0
export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}; unset J157_CRC RF_MF RF_SAVE RF_STOP RF_STORE PKV163 PKV164 KVSIGN
pt() { case $1 in U8|A2|G79*) echo $A/E-0194/$1.pt;; DB7) echo $A/E-0189/plans/DB7.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; *) return 3;; esac; }
run() { # SPEC OUTNAME SLOTS
 local j=$1 n=$2 h; h=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(d['plan'],'ZERO' if d['cmp']=='NONE' else d['cmp'],d.get('plan2','-'),d.get('cmp2','-'),d['driver'],d['mf'])")) || return 1
 unset E194_PLANB E194_CMPB; export E168_PLAN=$(pt ${h[0]}) E191_CMP=${h[1]} E93_MF=${3:-${h[5]}}; export RF_MF=$E93_MF; [ -f "$E168_PLAN" ] || { echo "$j: no plan file $E168_PLAN"; return 1; }; [ ${h[2]} = - ] || export E194_PLANB=$(pt ${h[2]}) E194_CMPB=${h[3]}
 export TRITON_CACHE_DIR=/tmp/triton_179k_${h[4]}_${h[0]}_${CUDA_VISIBLE_DEVICES:-0}
 python -u $C/refill179k.py --base refill179w.py --driver ${h[4]} --spec specs/$j.json --out $O/$n.jsonl --stat-from 100000 > logs/$n.log 2>&1; local r=$?
 grep "^\[pkv179k\]\|^\[w179\] [Kw]\|^\[p163\]\|^\[j107\] check [pwa]\|CHECKS PASS\|^\[refill\] [0-9]" logs/$n.log | cut -c1-600; [ $r = 0 ] || { [ -n "${RF_STOP:-}" ] && grep -q "stopped by RF_STOP" logs/$n.log && return 0; tail -n 25 logs/$n.log | cut -c1-600; return 1; }; }
chk() { if [ "$(python3 -c "import json;print(json.load(open('specs/$1.json'))['driver'])")" = joint179w ]; then python3 $C/verify179.py $1 $O/$2.jsonl; else python3 $C/mk179.py check $1 $O/$2.jsonl; fi; }
for j in "$@"; do r=0; case $j in
 unit179k) python -u $C/gpu179k.py 2>&1 | grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning" | cut -c1-900 | tee logs/$j.log; tail -n 1 logs/$j.log | grep -q "^gpu179k PASS" || { echo "gpu179k FAIL"; bad=1; };;
 s179k[jpsuf]) a=${j#s179k}; [ $a != f ] || [ -s $O/s179f.jsonl ] || bash $C/run179w.sh s179f || r=1; export J115_CHK=1 W179_ROWS=3 W179_LAYERS=0,7; { python3 $C/mk179k.py forced $a && run $j $j 8 && chk $j $j && python3 $C/mk179k.py agree $a; } || r=1; unset J115_CHK; [ $r = 0 ] && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 v179k_*) IFS=_ read -r _ n m <<< "$j"; s=q179b60${m:-R}0; [ $n = 200 ] || export RF_STOP=${V179_STEPS:-4000}; run $s $j $n && python3 $C/mk179k.py speed logs/$j.log || { echo "$j FAIL"; bad=1; }; unset RF_STOP;;
 w179k_*) IFS=_ read -r _ n m <<< "$j"; export RF_PROF=${V179_PROF:-1500} RF_STOP=1000000; run q179b60${m:-R}0 $j $n && grep '^\[prof\] .*ms a step' logs/$j.log && echo "$j complete" || { echo "$j FAIL"; bad=1; }; unset RF_PROF RF_STOP;;
 *) run $j ${j}_pk ${RF_SLOTS:-} && chk $j ${j}_pk && echo "$j complete" || { echo "$j FAIL"; bad=1; };;
esac; done; exit $bad
