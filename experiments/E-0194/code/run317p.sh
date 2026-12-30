#!/bin/bash
# run317p.sh PART...: step 317 b (= run300p.sh with price317.py): PART = P_LO-HI, P = write period (slots + 1), texts LO:HI -> E-0191/out/f/p317_P_LO-HI.npz
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=${S:-2048,4096,6144} SEED=${SEED:-0} KVSIGN=1 STATE=1 PLAN=none
for j in "$@"; do n=p317_$j L=logs/f_p317_$j.log t=$SECONDS
 [[ $j =~ ^([0-9]+)_([0-9]+)-([0-9]+)$ ]] || { echo "bad part $j"; exit 2; }; export PER=${BASH_REMATCH[1]}
 python -u $C/price317.py out/f/$n.npz r104_0,r104_1 E ${BASH_REMATCH[2]} ${BASH_REMATCH[3]} 1 > $L 2>&1; r=$?
 if [ $r = 0 ]; then grep -v Warn $L | tail -n 60 | cut -c1-500; echo "$n ok, $((SECONDS-t)) s"; else tail -n 20 $L | cut -c1-600; echo "$n FAIL"; rc=1; fi; done; exit $rc
