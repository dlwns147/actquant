#!/bin/bash
# E-0180 qualification (one GPU, serial): phase function (DM 1,2,5,6,7), encoded-index equality DM 7 vs DM 5 (identical inputs), kernel-level + engine-level dither checks of DM 7, DM 5 engine hash unchanged vs E-0175, switch-off sha, HX1017 ledgers.
X=/SSD/actquant_rloop/E-0180; cd $X; mkdir -p out; source $X/code/env170e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
step() { n=$1; shift; echo "== $n $(date +%T)"; "$@" > $X/out/$n.log 2>&1; echo "rc $? $n"; tail -n 3 $X/out/$n.log | cut -c1-300; }
cd $X/out
CAP=/SSD/actquant_rloop/E-0159/cap/cap_a.pt; DB7=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
step phase python3 $X/code/test_dith_kernel170.py
E93_MF=4 step eqidx python3 -u $X/code/eqidx180.py $CAP $DB7 eqidx.json 0,5,11,17,23 80
E93_MF=4 step kt_dm7 python3 -u $X/code/ktest170.py $CAP $DB7 kt_dm7.json 0,11,23 300 7 check
export E98T_MARGIN=4 E93_MF=16 E126_BP=0 E169_CHUNK=128 E170_CAPS=40,90,150,256,64,120,200,256 E170_B=4 E168_PLAN=$DB7
E170_DM=0 E170_TEST=0 step t_dm0 python3 -u $X/code/test170.py $E168_PLAN /SSD/actquant_rloop/E-0169/p1/zebra8.json t_dm0.json 256 8
for dm in 5 7; do E170_DM=$dm E170_TEST=1 E170_ORL=0,23 step t_dm$dm python3 -u $X/code/test170.py $E168_PLAN /SSD/actquant_rloop/E-0169/p1/zebra8.json t_dm$dm.json 256 8; done
export E168_PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt E93_MF=8
for dm in 0 5 7; do E170_DM=$dm step ledger_hx_dm$dm python3 -u $X/code/ledger170.py $E168_PLAN ledger_hx_dm$dm.json; done
echo QUAL-DONE
