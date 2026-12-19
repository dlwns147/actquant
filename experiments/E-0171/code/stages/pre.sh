export ENGDIR=${ENGDIR:-eng}
source /SSD/actquant_rloop/E-0171/code/env171x.sh
[ "$E171_OPT" = 1 ] && source /SSD/actquant_rloop/E-0171/code/dx_env.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
cd /SSD/actquant_rloop/E-0171/out
export E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E93_MF=16 E126_BP=0 E169_CHUNK=128 E170_DM=${E170_DM:-0} E170_TEST=0 E170_CAPS=40,90,150,256,64,120,200,256 E170_B=4 E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
python3 -u /SSD/actquant_rloop/E-0171/code/test170.py /SSD/actquant_rloop/E-0168/plans/plan_DB7.pt /SSD/actquant_rloop/E-0169/p1/zebra8.json ${OUTN:-pre.json} 256 8
