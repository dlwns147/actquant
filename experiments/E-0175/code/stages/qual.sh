#!/bin/bash
# E-0175 p1 qualification (one GPU, serial): phase function test, kernel-level + engine-level checks of DM 5 (Weyl, published) and DM 6 (plain SR), switch-off sha, HX1017 ledgers. Logs in out/.
X=/SSD/actquant_rloop/E-0175; cd $X; mkdir -p out; source $X/code/env170e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
step() { n=$1; shift; echo "== $n $(date +%T)"; "$@" > $X/out/$n.log 2>&1; echo "rc $? $n"; tail -n 3 $X/out/$n.log | cut -c1-300; }
cd $X/out
step phase python3 $X/code/test_dith_kernel170.py
for dm in 5 6; do E93_MF=4 step kt_dm$dm python3 -u $X/code/ktest170.py /SSD/actquant_rloop/E-0159/cap/cap_a.pt /SSD/actquant_rloop/E-0168/plans/plan_DB7.pt kt_dm$dm.json 0,11,23 300 $dm check; done
export E98T_MARGIN=4 E93_MF=16 E126_BP=0 E169_CHUNK=128 E170_CAPS=40,90,150,256,64,120,200,256 E170_B=4 E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
E170_DM=0 E170_TEST=0 step t_dm0 python3 -u $X/code/test170.py $E168_PLAN /SSD/actquant_rloop/E-0169/p1/zebra8.json t_dm0.json 256 8
for dm in 5 6; do E170_DM=$dm E170_TEST=1 E170_ORL=0,23 step t_dm$dm python3 -u $X/code/test170.py $E168_PLAN /SSD/actquant_rloop/E-0169/p1/zebra8.json t_dm$dm.json 256 8; done
export E168_PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt E93_MF=8
for dm in 0 5 6; do E170_DM=$dm step ledger_hx_dm$dm python3 -u $X/code/ledger170.py $E168_PLAN ledger_hx_dm$dm.json; done
echo QUAL-DONE
