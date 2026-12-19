#!/bin/bash
# kernel-level program on GPU 2 (small): dither checks (both modes, 5 layers), rtn baseline, bit-identity dump patched vs original tree (switch off)
C=/SSD/actquant_rloop/E-0170/code
bash $C/k_run.sh 1 0,5,11,17,23 300 kc_dm1
bash $C/k_run.sh 2 0,5,11,17,23 300 kc_dm2
bash $C/k_run.sh 0 0,5,11,17,23 300 kc_dm0
bash $C/k_run.sh 0 0,5,11 300 kd_patched dump
( source /SSD/actquant_rloop/E-0170/code/env170o.sh; cd /SSD/actquant_rloop/E-0170/out; export CUDA_VISIBLE_DEVICES=2 E93_MF=4 E126_S=1 E126_AUTO=/SSD/actquant_rloop/E-0168/eng/auto159.json:auto_max
  python3 -u ../code/ktest170.py /SSD/actquant_rloop/E-0159/cap/cap_a.pt /SSD/actquant_rloop/E-0168/plans/plan_DB7.pt kd_orig.json 0,5,11 300 0 dump > kd_orig.log 2>&1 )
echo finished > /SSD/actquant_rloop/E-0170/out/k_all.done
