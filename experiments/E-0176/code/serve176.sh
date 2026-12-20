#!/bin/bash
# serve176.sh NAME ROW PLANFILE TASK SEED ITEMS OUTDIR : one (arm, task, seed) on one GPU (CUDA_VISIBLE_DEVICES), 128-token chunk path, cap 16,384. ROW K3P = K3 g128 KV, B16P = bf16 KV. Run after env168e.sh. Resumable by item id.
NAME=$1; ROW=$2; PLAN=$3; TASK=$4; SEED=$5; ITEMS=$6; OUT=$7; X=/SSD/actquant_rloop/E-0168; C=/SSD/actquant_rloop/E-0176/code; GPU=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 5; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
KVW=3; [ "$ROW" = B16P ] && KVW=16     # E-0176 p2 (review F1): prefill KV width explicit per arm; 16 = no prefill K3 quantisation
PYTHONPATH=$C:$PYTHONPATH E169_KVW=$KVW E126_BP=0 E169_CHUNK=128 E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=${MF:-512} python -u $C/run176.py --row $ROW --task $TASK --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap 16384 ${NMAX:+--n $NMAX} > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
