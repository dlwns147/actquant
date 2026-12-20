# nsys.sh DM NAME DELAY DUR ENGDIR OPT : engine decode profile (graph on, 256 rows, chunk path) on GPU 0
export ENGDIR=$5
source /SSD/actquant_rloop/E-0181/code/env171x.sh
[ "$6" = 1 ] && source /SSD/actquant_rloop/E-0181/code/dx_env.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
cd /SSD/actquant_rloop/E-0181/out
export E93_MF=256 E170_DM=$1 E126_BP=0 E169_CHUNK=128 E170_SEEDBASE=169000
mkdir -p tp
nsys profile -o tp/nsys_$2 --force-overwrite true --trace=cuda --cuda-graph-trace=node --delay $3 --duration $4 python3 -u /SSD/actquant_rloop/E-0181/code/run170.py --row K3P --task math --seed 169000 --out tp --items /SSD/actquant_rloop/E-0168/items/tp_mix512.json --n 256 --cap 16384 --name $2 --no-rows --window $(( $3 + $4 + 20 )) > tp/$2.log 2>&1
nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true tp/nsys_$2.nsys-rep 2>/dev/null > tp/kern_$2.csv
