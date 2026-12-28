#!/bin/bash
# test210.sh STAGE.. (through gs14b.sh GPU test210.sh ..): tests and constants of arm T (step 210) one after another on one card; a stage does not start when one it rests on has not passed
#  t210off  (a) switch off = arm X's kernels, every byte -> 'test210 off PASS'
#  t210on   (b) 3-bit write, conversions, refilled slot, phases: against a second kernel text and against torch -> 'test210 on PASS'
#  s210l    (d) constants at 3 bit under the dither (run210l.sh) -> 'mk210 const PASS'
#  s179t    (c) smoke, BF16 store, every check on -> 's179t SMOKE PASS', then against arm X's smoke up to the first 3-bit head -> 'test210 same PASS'
#  s179kt   (c) the same tokens on the packed store -> 's179kt SMOKE PASS'
#  s210n    3-bit heads over 1.5 x the exact norm, T and X: the caller's gate -> 'test210 norm done'
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; L=$A/E-0191/logs; K=$A/E-0194/b/.t210; mkdir -p $K $L /tmp/triton_all; bad=0; export PYTHONDONTWRITEBYTECODE=1
need() { local q; for q in "$@"; do [ -e $K/$q ] || { echo "$q has not passed: $j not started"; return 1; }; done; }
py() { ( export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test210.py $1 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $L/$j.log | cut -c1-1200 ); grep -q "^test210 $1 $2" $L/$j.log; }
for j in "$@"; do r=0; rm -f "${K:?}"/"${j:?}"; case $j in
 t210off) py off PASS || r=1;;
 t210on) py on PASS || r=1;;
 s210l) need t210on && bash $C/run210l.sh s210l || r=1;;
 s179t) need t210off t210on s210l && bash $C/run210w.sh s179t && python3 $C/test210.py same || r=1;;
 s179kt) need s179t && bash $C/k210.sh s179kt || r=1;;
 s210n) need s210l && py norm done || r=1;;
 *) echo "unknown $j"; r=1;; esac
 [ $r = 0 ] && { touch $K/$j; echo "$j: PASS"; } || { echo "$j: FAIL"; bad=1; }; done; exit $bad
