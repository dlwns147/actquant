#!/bin/bash
# test211.sh STAGE.. (through gs14b.sh GPU test211.sh ..): tests and constants of arm B (step 211: 2-bit state codec without the dither) one after another on one card; a stage does not start when one it rests on has not passed
#  t211off  (a) switch off = arm X's kernels, every byte -> 'test211 off PASS'
#  t211on   (b) 2-bit write, conversions, refilled slot: two kernel texts, the true DM = 0 kernels, plain nearest torch reference -> 'test211 on PASS'
#  s211c    constants U2nz from U2nu (run211l.sh must be done; seconds) -> 'mk211 const PASS'
#  s179b    (c) smoke, BF16 store, every check on -> 's179b SMOKE PASS', then against arm X's smoke up to the first 2-bit head -> 'test211 same PASS'
#  s179kb   (d) the same tokens on the packed store -> 's179kb SMOKE PASS'
#  s211n    (e) 2-bit heads over 1.5 x the exact norm: B, X, nearest with X's constants; diagnostic only -> 'test211 norm done'
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; L=$A/E-0191/logs; O=$A/E-0194/b; K=$O/.t211; mkdir -p $K $L /tmp/triton_all; bad=0; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
need() { local q; for q in "$@"; do [ -e $K/$q ] || { echo "$q has not passed: $j not started"; return 1; }; done; }
py() { ( export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test211.py $1 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $L/$j.log | cut -c1-1200 ); grep -q "^test211 $1 $2" $L/$j.log; }
for j in "$@"; do r=0; rm -f "${K:?}"/"${j:?}"; case $j in
 t211off) py off PASS || r=1;;
 t211on) py on PASS || r=1;;
 s211c) python3 $C/mk211.py const 2>&1 | tee $L/$j.log; grep -q "^mk211 const PASS" $L/$j.log && for n in U2nz U2nu; do cp $A/E-0191/out/coef/${n}_cmp.npz $O/s211c.jsonl.${n}_cmp.npz || r=1; done || r=1;;
 s179b) need t211off t211on s211c && bash $C/run211w.sh s179b && python3 $C/test211.py same || r=1;;
 s179kb) need s179b && bash $C/k211.sh s179kb || r=1;;
 s211n) need s211c && py norm done || r=1;;
 *) echo "unknown $j"; r=1;; esac
 [ $r = 0 ] && { touch $K/$j; echo "$j: PASS"; } || { echo "$j: FAIL"; bad=1; }; done; exit $bad
