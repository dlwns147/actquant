source /SSD/actquant_rloop/E-0170/code/env170e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
cd /SSD/actquant_rloop/E-0170/out; python3 -u /SSD/actquant_rloop/E-0170/code/kbench170.py kbench.json 256 20 > kbench.log 2>&1
