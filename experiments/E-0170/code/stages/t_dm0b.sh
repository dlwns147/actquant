source /SSD/actquant_rloop/E-0170/code/env170e.sh
cd /SSD/actquant_rloop/E-0170/out
export E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E93_MF=16 E126_BP=0 E169_CHUNK=128 E170_DM=0 E170_TEST=0 E170_CAPS=40,90,150,256,64,120,200,256 E170_B=4 E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
python3 -u /SSD/actquant_rloop/E-0170/code/test170.py /SSD/actquant_rloop/E-0168/plans/plan_DB7.pt /SSD/actquant_rloop/E-0169/p1/zebra8.json t_dm0b.json 256 8
