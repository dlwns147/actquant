#!/bin/bash
# run181p.sh PART...: replay181.py on ONE GPU, in the container (started by gs14p.sh, prefix p181_) -> E-0191/out/f/p181_PART.npz, log logs/f_p181_PART.log      (run181.sh is another step's script)
#   smoke = text 0, cut 1152, pieces to 2,048, then parity with p164h_s0_0-8.npz | long_LO-HI = texts LO:HI, cut 1152, pieces to 6,912 | late_LO-HI = cuts 4224 and 6144, pieces to 2,048
#   ESTIMATED, not measured (the smoke tells): long, one text: 14,464 window tokens forward and back + 6,912 codec steps = 8 to 13 min and about 40 GB on an L40S, 36 GB of host memory a job, so at most four at once on gs14. Out of memory: LG=12 (half of the replay's share, more minutes)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; [ -f out/coef/P75_const.npz ] || { echo "no out/coef/P75_const.npz"; exit 4; }; nvidia-smi -L | head -1
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=OURS KREF=4 SEED=${SEED:-0} RG=${RG:-32}; LG0=${LG:-24}
for j in "$@"; do n=p181_$j L=logs/f_p181_$j.log; T=0,64,256,1024,2048; g=$LG0
 case $j in smoke) lo=0 hi=1 S=1152 PB=$T;; long_*-*) x=${j#long_}; lo=${x%-*} hi=${x#*-} S=1152 PB=$T,4096,6912;; late_*-*) x=${j#late_}; lo=${x%-*} hi=${x#*-} S=4224,6144 PB=$T; g=12;; *) echo "bad part $j"; exit 2;; esac
 [ -f out/f/$n.npz ] && [ "$(tail -n 1 $L 2>/dev/null)" = ok ] && { echo "$n is there"; continue; }
 LG=$g S=$S PB=$PB python -u $C/replay181.py out/f/$n.npz r104_0,r104_1 E $lo $hi 1 > $L 2>&1 && { grep '^texts\|^[0-9]' $L | cut -c1-400; echo "$n ok"; } || { tail -n 15 $L | cut -c1-500; echo "$n FAIL"; rc=1; continue; }
 [ $j != smoke ] || { S=$S PB=$PB python -u $C/replay181.py check out/f/$n.npz out/f/p164h_s0_0-8.npz || rc=1; }; done; exit $rc
