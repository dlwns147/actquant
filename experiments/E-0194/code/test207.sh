#!/bin/bash
# test207.sh STAGE.. (through gs14b.sh GPU test207.sh ..): the tests of arm V (step 207), one after another on one card; a stage does not start when an earlier one it rests on has not passed. ONE COMMAND: bash gs14b.sh GPU test207.sh t207unit s207x s207l s207v s207kv t207norm
#  t207unit   (a) K = 8 everywhere = the kernels of arm X, every byte; (b) kernels and steps of (bits, K) against the torch reference -> 'test207 unit PASS'
#  s207x      (a) the smoke texts through the whole driver, X's tables, K = 8 -> 's207x SMOKE PASS', then against s179y on file -> 'test207 x8 PASS'
#  s207l      constants V207_cmp.npz (run207l.sh) and the norm count of (d) -> 'law207 done'
#  s207v      (c) smoke of arm V on the BF16 store, every check on; verify207.py: ledger = formula at every token -> 's207v SMOKE PASS'
#  s207kv     the same tokens on the packed store, the engine of the accuracy runs -> 's207kv SMOKE PASS'
#  t207norm   (d) heads over 1.5 x the exact norm, a (bits, K), and which: the caller's gate
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; L=$A/E-0191/logs; K=$A/E-0194/b/.t207; mkdir -p $K $L /tmp/triton_all; bad=0
need() { local q; for q in "$@"; do [ -e $K/$q ] || { echo "$q has not passed: $j not started"; return 1; }; done; }
for j in "$@"; do r=0; rm -f $K/$j; case $j in
 t207unit) ( export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test207.py unit 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $L/$j.log | cut -c1-1200 ); grep -q "^test207 unit PASS" $L/$j.log || r=1;;
 s207x) need t207unit && bash $C/run207w.sh s207x && python3 $C/test207.py x8 || r=1;;
 s207l) [ -s $A/E-0194/b/s207l.jsonl.npz ] && [ -s $A/E-0191/out/coef/V207_cmp.npz ] && echo "s207l is on file" || bash $C/run207l.sh s207l || r=1;;
 s207v) need s207x s207l && bash $C/run207w.sh s207v || r=1;;
 s207kv) need s207v && bash $C/k207.sh s207kv || r=1;;
 t207norm) python3 $C/test207.py norm | tee $L/$j.log; r=${PIPESTATUS[0]};;
 *) echo "unknown $j"; r=1;; esac
 [ $r = 0 ] && { touch $K/$j; echo "$j: PASS"; } || { echo "$j: FAIL"; bad=1; }; done; exit $bad
