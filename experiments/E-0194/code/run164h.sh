#!/bin/bash
# run164h.sh PART...: price164h.py (every KV head and state head by itself, deployed KV codec, reference KV 4 bit) on ONE GPU -> E-0191/out/f/p164h_PART.npz, log logs/f_p164h_PART.log
#   smoke = 2 texts; sSEED_LO-HI = texts LO:HI of the 32 fork texts (step 104, arm E). 53 GB measured for price103 with B=2 (the same tensors): RTX PRO 6000 or H200. B=1 with S=1152, S=4224, S=6144 apart and TAG on a 48 GB card
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; [ -f out/coef/P75_const.npz ] || { echo "no out/coef/P75_const.npz"; exit 4; }
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=OURS KREF=4 S=${S:-1152,4224,6144}
for j in "$@"; do a=0 b=2 s=0; [ $j = smoke ] || { [[ $j =~ ^s([0-9]+)_([0-9]+)-([0-9]+)$ ]] || { echo "bad part $j"; exit 2; }; s=${BASH_REMATCH[1]} a=${BASH_REMATCH[2]} b=${BASH_REMATCH[3]}; }
n=p164h_$j${TAG:+_$TAG}; L=logs/f_$n.log
SEED=$s python -u $C/price164h.py out/f/$n.npz r104_0,r104_1 E $a $b ${B:-2} > $L 2>&1 && { grep "^texts\|^[0-9]\|^ok" $L | cut -c1-900; [ $j != smoke ] || python -u $C/chk164h.py out/f/$n.npz || rc=1; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
