#!/bin/bash
# k_run.sh DM LAYERS T OUTNAME [mode] : kernel-level test on gs15 GPU 2 (<3 GB, small, allowed beside a selector run)
source /SSD/actquant_rloop/E-0170/code/env170e.sh; cd /SSD/actquant_rloop/E-0170/out
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2} E93_MF=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
python3 -u ../code/ktest170.py /SSD/actquant_rloop/E-0159/cap/cap_a.pt /SSD/actquant_rloop/E-0168/plans/plan_DB7.pt $4.json $2 $3 $1 ${5:-check} > $4.log 2>&1
