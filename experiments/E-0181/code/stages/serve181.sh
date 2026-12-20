#!/bin/bash
# serve181.sh NAME ENGDIR PLANFILE TASK SEED ITEMS OUTDIR : one (arm, task, seed) PoC run on GPU 1 (E-0177 serve177.sh settings: E-0173 engine settings, quad DM 1, chunk path, cap 16,384, MF 512), kernel from ENGDIR
NAME=$1; export ENGDIR=$2; PLAN=$3; TASK=$4; SEED=$5; ITEMS=$6; OUT=$7
source /SSD/actquant_rloop/E-0181/code/env171x.sh
source /SSD/actquant_rloop/E-0181/code/dx_env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-1} E170_DM=1 E126_BP=0 E169_CHUNK=128 E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E93_MF=512
[ "$E171_PT" = 1 ] && echo table
mkdir -p $OUT; cd /SSD/actquant_rloop/E-0181/out
( while true; do echo "$(date +%s) $(nvidia-smi -i ${GPU:-1} --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 5; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
python -u /SSD/actquant_rloop/E-0181/code/run170.py --row K3P --task $TASK --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap 16384 > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
