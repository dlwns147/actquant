#!/bin/bash
# run122.sh LAB_LO-HI...: step 122 (TEXT): price103.py on the WikiText-2 windows of calib152 (E-0191/specs/w122.json, s = 512, HOR 2048) -> E-0191/out/f/p122_LAB_LO-HI.npz; LAB = own | draw
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; [ -f out/coef/P75_const.npz ] || { echo "no const"; exit 4; }
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True S=512 HOR=2048 KVC=KIVI SEED=0
for j in "$@"; do l=${j%%_*} r=${j#*_}; a=${r%-*} b=${r#*-}; n=p122_$j; L=logs/f_$n.log
LAB=$l python -u $C/price103.py out/f/$n.npz w122 - $a $b ${B:-4} > $L 2>&1 && { grep "^texts\|^[0-9]\|^ok" $L | cut -c1-700; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
