export ENGDIR=eng
source /SSD/actquant_rloop/E-0171/code/env171x.sh
source /SSD/actquant_rloop/E-0171/code/dx_env.sh
export CUDA_VISIBLE_DEVICES=0 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
cd /SSD/actquant_rloop/E-0171/out
EQ_NEW=/SSD/actquant_rloop/E-0171/code/kernel/gdn126s_final.py EQ_OLD=/SSD/actquant_rloop/E-0171/code/kernel/gdn126s_E0170.py python3 -u /SSD/actquant_rloop/E-0171/code/eqk171.py eqk_final.json 256 8 all -1 10 > eqk_final.log 2>&1
grep -E "^DM|^\{" eqk_final.log
