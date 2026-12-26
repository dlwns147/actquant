#!/bin/bash
# run130.sh SPEC_LO-HI ...: step 130, inject130.py on one GPU over windows LO:HI of spec w122 | w125 -> E-0191/out/f/p130_SPEC_LO-HI.npz; smoke = first window, HOR 512
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for f in out/coef/P75_const.npz ../E-0194/I7.pt ../E-0194/q117.npz ../E-0183/plans/HX1017.pt; do [ -f $f ] || { echo "missing $f"; exit 4; }; done
for j in "$@"; do L=logs/f_p130_$j.log; H=2048; s=512 w=${j%%_*} r=${j#*_}; [ $j = smoke ] && { w=w122 r=0-1 H=512; }
HOR=$H S=$s python -u $C/inject130.py out/f/p130_$j.npz $w ${r%-*} ${r#*-} > $L 2>&1; e=$?; grep "^PASS\|^FAIL\|^ALL\|^texts" $L | cut -c1-900; [ $e = 0 ] && echo "$j ok" || { rc=1; tail -n 12 $L | cut -c1-600; echo "$j FAIL"; }; done; exit $rc
