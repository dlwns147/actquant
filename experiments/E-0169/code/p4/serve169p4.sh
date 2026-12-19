#!/bin/bash
# serve169p4.sh NAME PLANFILE TASK SEED ITEMS OUTDIR [CAP]: verdict scoring on the 128-token chunk path (E126_BP=0 E169_CHUNK=128, p1 run169.py), reference-codec engine. Run after env168e.sh, one GPU (CUDA_VISIBLE_DEVICES).
NAME=$1; PLAN=$2; TASK=$3; SEED=$4; ITEMS=$5; OUT=$6; CAP=${7:-16384}; X=/SSD/actquant_rloop/E-0168; P1=/SSD/actquant_rloop/E-0169/p1; GPU=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 2; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
[ "$TASK" = ruler ] && { export E126_BPMAX=${E126_BPMAX:-1}; MF=${MF:-64}; }
PYTHONPATH=$P1:$PYTHONPATH E126_BP=0 E169_CHUNK=128 E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=${MF:-512} python -u $P1/run169.py --row K3P --task $TASK --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap $CAP > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
