#!/bin/bash
# run121c.sh smoke | S_LO-HI ...: step 121, inject121c.py on ONE GPU over texts LO:HI of spec t116_S -> E-0191/out/f/p121_S_LO-HI.npz; smoke = first text of t116_2048, HOR 512
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for f in out/coef/P75_const.npz ../E-0194/I7.pt ../E-0194/q117.npz ../E-0183/plans/HX1017.pt; do [ -f $f ] || { echo "missing $f"; exit 4; }; done
for j in "$@"; do L=logs/f_p121b_$j.log; H=2048; s=${j%%_*} r=${j#*_}; [ $j = smoke ] && { s=2048 r=0-1 H=512; }
HOR=$H S=$s python -u $C/inject121c.py out/f/p121b_$j.npz t116_$s ${r%-*} ${r#*-} > $L 2>&1; e=$?; grep "^PASS\|^FAIL\|^ALL\|^texts" $L | cut -c1-900; [ $e = 0 ] && echo "$j ok" || { rc=1; tail -n 12 $L | cut -c1-600; echo "$j FAIL"; }; done; exit $rc
