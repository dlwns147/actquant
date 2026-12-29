#!/bin/bash
# run277p.sh PART...: step 277. PART = A_LO-HI | B_LO-HI -> E-0191/out/f/p277_PART.npz (prices / moments), log f_p277_PART.log. B needs out/f/p277_fit.npz (fit277.py)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; rc=0
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=4224 SEED=0 KVSIGN=1 STATE=1
for j in "$@"; do [[ $j =~ ^([AB])_([0-9]+)-([0-9]+)$ ]] || { echo "bad part $j"; exit 2; }; n=p277_$j L=logs/f_p277_$j.log t=$SECONDS
 M277=${BASH_REMATCH[1]} OUT277=out/f/$n.npz IN277=out/f/p277_fit.npz python -u $C/price277.py /tmp/$n.kv.npz r104_0,r104_1 E ${BASH_REMATCH[2]} ${BASH_REMATCH[3]} 1 > $L 2>&1 && { grep "^[0-9]\|^ok" $L | cut -c1-200; echo "$n ok, $((SECONDS-t)) s"; } || { tail -n 15 $L | cut -c1-500; echo "$n FAIL"; rc=1; }; rm -f /tmp/$n.kv.npz; done; exit $rc
