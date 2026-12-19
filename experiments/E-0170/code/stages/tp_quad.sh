source /SSD/actquant_rloop/E-0170/code/env170e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2} E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
cd /SSD/actquant_rloop/E-0170/out
export E93_MF=256 E170_DM=1 E126_BP=0 E169_CHUNK=128 E170_SEEDBASE=169000
mkdir -p tp; nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader > tp/gpu_before_quad.txt
python3 -u /SSD/actquant_rloop/E-0170/code/run170.py --row K3P --task math --seed 169000 --out tp --items /SSD/actquant_rloop/E-0168/items/tp_mix512.json --n 256 --cap 16384 --name quad --no-rows --window 300 > tp/quad.log 2>&1
