# E-0181 env on GPU 1
export ENGDIR=${ENGDIR:-eng}
source /SSD/actquant_rloop/E-0181/code/env171x.sh
source /SSD/actquant_rloop/E-0181/code/dx_env.sh
export CUDA_VISIBLE_DEVICES=1 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
cd /SSD/actquant_rloop/E-0181/out
