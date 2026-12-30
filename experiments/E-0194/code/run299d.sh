#!/bin/bash
# run299d.sh (= run294c.sh with meas299d.py) TAG_LO-HI... (step 294, inside the container, started by gs14p.sh GPU run294.sh m294_ TAG_LO-HI): KL of the whole plans in E-0194/plansTAG.npz (copied beside code/) on calibration texts LO:HI (r104_0,r104_1, set E) -> E-0191/out/f/m294_TAG_LO-HI.npz
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; rc=0
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=${S:-2048,4096,6144} SEED=0 KVSIGN=1 STATE=1
for j in "$@"; do n=m294_$j L=logs/f_m294_$j.log; mv -n $L $L.r1 2>/dev/null; T=${j%_*}; Q=${j##*_}; SP=r104_0,r104_1 ST=E; if [[ $T == x* ]]; then T=${T#x} ST=s293R SP=$(echo q179c50V_h285_n{1..8} | tr ' ' ,) S=2560; elif [[ $T == c* ]]; then S=3072; fi      # TAG starting with c: calibration texts, one window at 3,072; with x in front: the 40 unseen texts of step 285 (reference rows), one window
 python -u $C/meas299d.py out/f/$n.npz $C/../plans$T.npz $SP $ST ${Q%-*} ${Q#*-} ${CH:-26} > $L 2>&1; r=$?
 if [ $r = 0 ]; then grep -a -v Warn $L | tail -n 20 | cut -c1-300; echo "$n ok"; else tail -n 20 $L | cut -c1-600; echo "$n FAIL"; rc=1; fi; done; exit $rc
