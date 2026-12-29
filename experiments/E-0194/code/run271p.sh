#!/bin/bash
# run271p.sh PART...: step 271, prices of all state heads and KV units (price179h.py, common KV code, signs on, reference KV 4 bit) with the text's OWN tokens as labels and a weight a token; one cut (4,224), one text a batch
#   PART = need_LO-HI | ones_LO-HI: weights E-0194/wneed271.npz (need of old content) or E-0194/wones271.npz (all 1 = the plain price on the same labels) -> E-0191/out/f/p271_PART.npz, logs/f_p271_PART.log
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; nvidia-smi -L | head -1
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=4224 SEED=0 KVSIGN=1 STATE=1
for j in "$@"; do [[ $j =~ ^(need|ones)_([0-9]+)-([0-9]+)$ ]] || { echo "bad part $j"; exit 2; }; n=p271_$j L=logs/f_p271_$j.log t=$SECONDS
 [ -f out/f/$n.npz ] && [ "$(tail -n 1 $L 2>/dev/null)" = ok ] && { echo "$n is there"; continue; }
 WEIGHTS=$A/E-0194/w${BASH_REMATCH[1]}271.npz python -u $C/price179h.py out/f/$n.npz r104_0,r104_1 E ${BASH_REMATCH[2]} ${BASH_REMATCH[3]} 1 > $L 2>&1 && { grep "^texts\|^[0-9]" $L | cut -c1-300; echo "$n ok, $((SECONDS-t)) s"; } || { tail -n 15 $L | cut -c1-500; echo "$n FAIL"; rc=1; }; done; exit $rc
