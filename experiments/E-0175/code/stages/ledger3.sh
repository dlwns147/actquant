source /SSD/actquant_rloop/E-0175/code/env170e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2} E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
cd /SSD/actquant_rloop/E-0175/out
export E93_MF=8
for dm in 0 1; do E170_DM=$dm E126_BP=0 E169_CHUNK=128 python3 -u /SSD/actquant_rloop/E-0175/code/ledger170.py $E168_PLAN ledger_dm$dm.json > ledger_dm$dm.log 2>&1; done
