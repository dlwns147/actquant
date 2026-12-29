#!/bin/bash
# run293.sh PART...: step 293, prices at the reached plan (price293.py), one GPU, inside the container (started as run271p.sh, or by gs14p.sh GPU run293.sh p293_ PART)
#   PART = LO-HI: texts LO:HI of the 32 calibration texts (r104_0,r104_1, set E, order of p164h) -> E-0191/out/f/p293_LO-HI.npz, log logs/f_p293_LO-HI.log; started again it goes on after the texts in the file. Several cards: disjoint ranges
#   check = checks A B C D on text 0 at s = 4,096 (numbers of D -> out/f/p293_check.npz) | cpu = the test without GPU
#   PLAN (default E-0194/plan293.npz beside code/; has to be copied there with the code), S and TEXT may be set outside
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=${S:-2048,4096,6144} SEED=${SEED:-0} KVSIGN=1 STATE=1 PLAN=${PLAN:-$C/../plan293.npz}
for j in "$@"; do n=p293_$j L=logs/f_p293_$j.log t=$SECONDS
 if [ $j = cpu ]; then OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= python -u $C/price293.py cpu > $L 2>&1; r=$?
 else [ -f out/coef/P75_const.npz ] || { echo "no out/coef/P75_const.npz"; exit 4; }; [ "$PLAN" = none ] || [ -f "$PLAN" ] || { echo "no plan $PLAN"; exit 4; }
  if [ $j = checkB ]; then NOA=1 python -u $C/price293.py check out/f/$n.npz r104_0,r104_1 E ${TEXT:-0} > $L 2>&1; r=$?
  elif [ $j = A2 ]; then LAB=own python -u $C/price293.py A2 r104_0,r104_1 E ${TEXT:-0} > $L 2>&1; r=$?
  elif [ $j = check ]; then python -u $C/price293.py check out/f/$n.npz r104_0,r104_1 E ${TEXT:-0} > $L 2>&1; r=$?
  elif [[ $j =~ ^([0-9]+)-([0-9]+)$ ]]; then python -u $C/price293.py out/f/$n.npz r104_0,r104_1 E ${BASH_REMATCH[1]} ${BASH_REMATCH[2]} 1 > $L 2>&1; r=$?
  else echo "bad part $j"; exit 2; fi; fi
 if [ $r = 0 ]; then grep -v Warn $L | tail -n 60 | cut -c1-500; echo "$n ok, $((SECONDS-t)) s"; else tail -n 20 $L | cut -c1-600; echo "$n FAIL"; rc=1; fi; done; exit $rc
