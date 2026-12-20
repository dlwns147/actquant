#!/bin/bash
# serve177.sh NAME PLANFILE TASK SEED ITEMS OUTDIR : one (arm, task, seed) on one GPU (CUDA_VISIBLE_DEVICES) with the E-0173 engine (run170.py unchanged; E170_DM from the env file sourced by the caller; chunk path E126_BP=0 E169_CHUNK=128), cap 16,384. Resumable by item id. = E-0173 serve170.sh with E-0177 paths.
NAME=$1; PLAN=$2; TASK=$3; SEED=$4; ITEMS=$5; OUT=$6; X=/SSD/actquant_rloop/E-0173; GPU=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 5; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=${MF:-512} python -u $X/code/run170.py --row K3P --task $TASK --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap 16384 ${NMAX:+--n $NMAX} > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
