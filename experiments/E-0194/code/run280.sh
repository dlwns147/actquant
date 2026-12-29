#!/bin/bash
# run278p.sh LO-HI..: step 278 (kl280.py) -> E-0191/out/f/p280_LO-HI.npz, logs/f_p280_LO-HI.log
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; rc=0
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=KIVI179 KREF=4 S=4224 SEED=0 KVSIGN=1 STATE=1
for j in "$@"; do L=logs/f_p280_$j.log; python -u $C/kl280.py out/f/p280_$j.npz ${j%-*} ${j#*-} > $L 2>&1 && grep "KL m nats\|^ok" $L | cut -c1-400 || { tail -n 15 $L | cut -c1-500; echo FAIL; rc=1; }; done; exit $rc
