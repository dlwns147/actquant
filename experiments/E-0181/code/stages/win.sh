# win.sh NAME DM ENGDIR OPT [WINDOW=300] : engine window (as E-0170 tp_*.sh) on GPU 0, fixed items tp_mix512 first 256
export ENGDIR=$3
source /SSD/actquant_rloop/E-0181/code/env171x.sh
[ "$4" = 1 ] && source /SSD/actquant_rloop/E-0181/code/dx_env.sh; [ "$6" = pt ] && export E171_PT=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
cd /SSD/actquant_rloop/E-0181/out
export E93_MF=256 E170_DM=$2 E126_BP=0 E169_CHUNK=128 E170_SEEDBASE=169000
mkdir -p tp; nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader > tp/gpu_before_$1.txt
python3 -u /SSD/actquant_rloop/E-0181/code/run170.py --row K3P --task math --seed 169000 --out tp --items /SSD/actquant_rloop/E-0168/items/tp_mix512.json --n 256 --cap 16384 --name $1 --no-rows --window ${5:-300} > tp/$1.log 2>&1
tail -2 tp/$1.log | cut -c1-250
