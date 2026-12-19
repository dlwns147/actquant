#!/bin/bash
# serve169.sh NAME PLANFILE SEED ITEMS OUTDIR : one selector run (task sel) on one GPU (CUDA_VISIBLE_DEVICES). Resumable by item id. Run after `source E-0168/code/env168e.sh`.
NAME=$1; PLAN=$2; SEED=$3; ITEMS=$4; OUT=$5; X=/SSD/actquant_rloop/E-0168; P=/SSD/actquant_rloop/E-0172; C=/SSD/actquant_rloop/E-0172/code/p2; GPU=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 5; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=${MF:-512} python -u $C/run169sel.py --row K3P --task sel --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap 16384 > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
