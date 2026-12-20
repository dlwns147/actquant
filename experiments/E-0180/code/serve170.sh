#!/bin/bash
# serve170.sh NAME PLANFILE TASK SEED ITEMS OUTDIR [CAP]: score one (arm, task, seed, block) on one GPU (CUDA_VISIBLE_DEVICES) with the E-0170 engine (chunk path E126_BP=0 E169_CHUNK=128, E170_DM from the env file).
# Run after env170_quad.sh / env170_iid.sh.  = serve168.sh with run170.py.
NAME=$1; PLAN=$2; TASK=$3; SEED=$4; ITEMS=$5; OUT=$6; CAP=${7:-16384}; X=/SSD/actquant_rloop/E-0180; GPU=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 1; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
[ "$TASK" = ruler ] && { export E126_BPMAX=${E126_BPMAX:-1}; MF=${MF:-64}; }
E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=${MF:-512} python -u $X/code/run170.py --row K3P --task $TASK --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap $CAP $E170_EXTRA > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
