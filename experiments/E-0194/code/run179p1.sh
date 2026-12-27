#!/bin/bash
# run179p.sh PART...: prices of every KV head under the common KV code and the 128 window (price179h.py), one GPU, inside the container (started by gs14p.sh). Reference KV 4 bit, cuts at 1152 4224 6144, labels drawn with SEED, the 32 texts of p164h in its order
#   PART = kN_LO-HI (KV heads only, KVSIGN = N, texts LO:HI) -> E-0191/out/f/p179h_kN_LO-HI.npz, log logs/f_p179h_kN_LO-HI.log | smokeN = texts 0:2 | stN_LO-HI = with the state heads. gs14p.sh fetches the npz and the log of every PART by these names
#   Memory of an L40S (46 GB): p164h with 2 texts a batch (6 rows) took 53 GB, 26 of them the state's adjoints (2,049 x 192 x 128 x 128 x 4 B). KV alone does not keep them: about 27 GB with 2 texts. With the state heads: one text a batch, 34 GB and 930 to 960 s a TEXT on an L40S (measured, run164k.sh)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; [ -f out/coef/P75_const.npz ] || { echo "no out/coef/P75_const.npz"; exit 4; }; nvidia-smi -L | head -1
export B=1      # 2 texts a batch need over 44 GB (r2765)
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=${S:-1152,4224,6144} SEED=${SEED:-0}
one() { # NAME SIGN STATE LO HI BATCH
 local n=p179h_$1 L=logs/f_p179h_$1.log t=$SECONDS; [ -f out/f/$n.npz ] && [ "$(tail -n 1 $L 2>/dev/null)" = ok ] && { echo "$n is there"; return 0; }
 KVSIGN=$2 STATE=$3 python -u $C/price179h.py out/f/$n.npz r104_0,r104_1 E $4 $5 $6 > $L 2>&1 && python -u $C/price179h.py check out/f/$n.npz > $L.chk 2>&1 && { grep "^texts\|^[0-9]" $L | cut -c1-700; tail -n 2 $L.chk; echo "$n ok, $((SECONDS-t)) s"; } || { tail -n 15 $L | cut -c1-500; cat $L.chk 2>/dev/null | tail -n 5; echo "$n FAIL"; return 1; }; }
for j in "$@"; do
 if [[ $j =~ ^smoke([01])$ ]]; then one $j ${BASH_REMATCH[1]} 0 0 2 2 || rc=1
 elif [[ $j =~ ^k([01])_([0-9]+)-([0-9]+)$ ]]; then one $j ${BASH_REMATCH[1]} 0 ${BASH_REMATCH[2]} ${BASH_REMATCH[3]} ${B:-2} || rc=1
 elif [[ $j =~ ^st([01])_([0-9]+)-([0-9]+)$ ]]; then one $j ${BASH_REMATCH[1]} 1 ${BASH_REMATCH[2]} ${BASH_REMATCH[3]} 1 || rc=1
 else echo "bad part $j"; exit 2; fi; done; exit $rc
