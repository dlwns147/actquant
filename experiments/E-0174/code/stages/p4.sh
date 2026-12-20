#!/bin/bash
# E-0174 p4: fork174.py (decode cadence) alone on the existing out/roll16.jsonl (no regeneration)
X=/SSD/actquant_rloop/E-0174; cd $X; source /SSD/actquant_rloop/E-0168/code/env168e.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0169/p1:$PYTHONPATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E98T_MARGIN=4 E126_S=1 E126_AUTO=/SSD/actquant_rloop/E-0168/eng/auto159.json:auto_max E126_BP=0 E169_CHUNK=128
export E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
ls -l $X/out/roll16.jsonl
E93_MF=16 python3 -u $X/code/fork174.py $X/out/roll16.jsonl $X/out/fork174_p2.json 16 > out/fork.log 2>&1; echo "fork rc $?"
tail -n 8 out/fork.log | cut -c1-300
echo P3-DONE
