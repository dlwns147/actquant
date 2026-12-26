#!/bin/bash
# run143.sh s143 | k143_O | k143_{law,HX,A2u,E32,I7,W32,DB7,D32e} ... | all: step 143, kl143.py on one GPU, settings of run138.sh -> E-0194/b/NAME.jsonl* (.kl143.npz, k143_O also .ref143.npz 277 MB), log E-0191/logs/NAME.log. A complete spec is not run again; k143_O must be there before any other k143_ (all = O first, then the eight)
#  s143 = smoke, 2 texts to 1,280 tokens, 6 rows: s143o (original, saves its log-probabilities), s143r (the original against itself), s143d (W4 values loaded like the original's), s143p (HX1017), s143l (its mean law), all with joint138.py's own checks of the exact KV (J115_CHK), then smoke143.py -> s143 SMOKE PASS / FAIL
#  E-0194/code is NOT on PYTHONPATH. Specs come from mk143.py (host)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_RSR=0 E194_COPY=0
pt() { case $1 in HX1017) echo $A/E-0183/plans/HX1017.pt;; DB7) echo $A/E-0189/plans/DB7.pt;; A2|I7|E32|W32|D32e) echo $A/E-0194/$1.pt;; *) return 3;; esac; }
run() { local j=$1 o=$O/$1.jsonl p; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d['lin'] or '-')")) || { echo "$j FAIL: no spec"; return 1; }
 export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_143_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}; [ -f "$E168_PLAN" ] || { echo "$j FAIL: plan ${p[1]} missing here"; return 3; }; unset E191_LIN; [ ${p[3]} = - ] || export E191_LIN=${p[3]}
 python -u $C/kl143.py --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[k143\]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j ok"; } || { grep "^\[k143\]\|^\[j107\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
full() { local j=$1 o=$O/$1.jsonl; if [ $o.kl143.npz -nt specs/$j.json ] && { [ $j != k143_O ] || [ -f $o.ref143.npz ]; } && grep -q "^\[k143\] ALL CHECKS PASS" logs/$j.log 2>/dev/null; then echo "$j complete, kept"; return 0; fi
 [ $j = k143_O ] || [ -f $O/k143_O.jsonl.ref143.npz ] || { echo "$j FAIL: k143_O.jsonl.ref143.npz is not here"; return 4; }; run $j; }
[ "$*" = all ] && set -- k143_O k143_law k143_HX k143_I7 k143_E32 k143_DB7 k143_D32e k143_W32 k143_A2u
for j in "$@"; do case $j in
 s143) b=0; for k in o r d p l; do J115_CHK=1 run s143$k || { b=1; break; }; done; [ $b = 1 ] || { python3 $C/smoke143.py > logs/s143.log 2>&1 || b=1; cat logs/s143.log; }; [ $b = 0 ] && echo "s143 SMOKE PASS" || { echo "s143 SMOKE FAIL"; rc=1; };;
 k143_O|k143_law|k143_HX|k143_A2u|k143_E32|k143_I7|k143_W32|k143_DB7|k143_D32e) full $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
