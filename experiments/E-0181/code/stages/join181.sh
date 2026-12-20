# join181.sh GPU OUTN [CODEC=r2h] : E-0170 test170 with oracle + join check (E170_TEST=1), 8 zebra items (7-9 prefill pieces each), R2H kernel, torch-side codec per E181_CODEC
export ENGDIR=eng_R2H
source /SSD/actquant_rloop/E-0181/code/env171x.sh
source /SSD/actquant_rloop/E-0181/code/dx_env.sh
export CUDA_VISIBLE_DEVICES=$1 E181_CODEC=${3:-r2h}
cd /SSD/actquant_rloop/E-0181/out
export E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E93_MF=16 E126_BP=0 E169_CHUNK=128 E170_DM=1 E170_TEST=1 E170_ORL=${E170_ORL:-0} E170_CAPS=40,90,150,256,64,120,200,256 E170_B=4 E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
python3 -u /SSD/actquant_rloop/E-0181/code/test170.py /SSD/actquant_rloop/E-0168/plans/plan_DB7.pt /SSD/actquant_rloop/E-0169/p1/zebra8.json $2 256 8
