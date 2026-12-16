#!/bin/bash
# E-0128 p32 step 1 setup (gs15 aqrl_main): p32/addr with 8 plans + runs.json
cd /SSD/actquant_rloop/E-0128 || exit 1; mkdir -p p32/addr logs; A=p32/addr
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh
cp results_p32/runs.json $A/runs.json
for t in FULL82 DIAG82 FLOOR82; do cp results_p32/plans/bits_$t.npy results_p32/plans/kv_$t.json $A/; done
python code/mkplan27.py calib118.pt $A FULL82 DIAG82 FLOOR82
cp p29/addr/kv_DG82.json p29/addr/plan_DG82.pt $A/
cp p24/plans_w16/kv_JOINT82.json $A/kv_JW82.json; cp p24/plans_w16/plan_JOINT82.pt $A/plan_JW82.pt
cp p28/plans/kv_GJ82.json p28/plans/plan_GJ82.pt $A/
cp p26/plans/kv_P82_K3u0.json p26/plans/plan_P82_K3u0.pt $A/
cp p24/plans_w16/kv_K3D82.json $A/kv_G82.json; cp /SSD/actquant_rloop/E-0136/plans/plan_G9.pt $A/plan_G82.pt
ls -l $A
