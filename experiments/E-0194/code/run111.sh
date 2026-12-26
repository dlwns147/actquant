#!/bin/bash
# run111.sh smoke | LO-HI ...: step 111, inject111.py on ONE GPU, parts one after another. smoke = 1 text, 256 tokens, every check -> E-0191/out/f/s111_smoke.npz; LO-HI = texts of n110_I7 (lane none, by group; frozen set 0-8) -> out/f/p111_LO-HI.npz. Log E-0191/logs/f_p111_PART.log
# env B texts at once (1 on 46 GB, 4 on 96 GB)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True S=2048
for f in specs/n110_I7.json out/coef/P75_const.npz ../E-0194/I7.pt ../E-0194/H7.pt ../E-0183/plans/HX1017.pt; do [ -f $f ] || { echo "missing $f"; exit 4; }; done
for j in "$@"; do L=logs/f_p111_$j.log; case $j in
 smoke) CHK=1 HOR=256 python -u $C/inject111.py out/f/s111_smoke.npz 0 1 > $L 2>&1;;
 *) [[ $j =~ ^([0-9]+)-([0-9]+)$ ]] || { echo "bad part $j"; exit 2; }; HOR=2048 python -u $C/inject111.py out/f/p111_$j.npz ${BASH_REMATCH[1]} ${BASH_REMATCH[2]} ${B:-1} > $L 2>&1;;
 esac; r=$?; grep "^PASS\|^FAIL\|^ALL\|^texts\|^[0-9]\|^\[" $L | cut -c1-700; [ $r = 0 ] && echo "$j ok" || { rc=1; tail -n 12 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
