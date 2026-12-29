#!/bin/bash
# run275p.sh PART...: step 275, KV-unit prices with the reference KV at KREF bit (price275.py), same 32 texts, cuts, labels, signs as p179h_k1. PART = rKREF_LO-HI -> E-0191/out/f/p275_PART.npz, logs/f_p275_PART.log
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 S=1152,4224,6144 SEED=0 KVSIGN=1 STATE=0
for j in "$@"; do [[ $j =~ ^r([234])_([0-9]+)-([0-9]+)$ ]] || { echo "bad part $j"; exit 2; }; n=p275_$j L=logs/f_p275_$j.log t=$SECONDS
 KREF=${BASH_REMATCH[1]} python -u $C/price275.py out/f/$n.npz r104_0,r104_1 E ${BASH_REMATCH[2]} ${BASH_REMATCH[3]} 1 > $L 2>&1 && { grep "^texts\|^[0-9]" $L | cut -c1-300; echo "$n ok, $((SECONDS-t)) s"; } || { tail -n 15 $L | cut -c1-500; echo "$n FAIL"; rc=1; }; done; exit $rc
