#!/bin/bash
# serve176.sh NAME ROW PLANFILE TASK SEED ITEMS OUTDIR : one (arm, task, seed) on one GPU (CUDA_VISIBLE_DEVICES), 128-token chunk path, cap 16,384. ROW K3P = K3 g128 KV, B16P = bf16 KV. Run after env168e.sh. Resumable by item id.
NAME=$1; ROW=$2; PLAN=$3; TASK=$4; SEED=$5; ITEMS=$6; OUT=$7; X=/SSD/actquant_rloop/E-0168; C=/SSD/actquant_rloop/E-0176/code; GPU=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 5; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
# E-0176 p3: arena rows (E93_MF) sized per arm from per-row bytes (p2 pf logs: DB7/K3 125 MiB, fp32/K3 168, DB7/bf16 559, fp32/bf16 601 per row at Tmax 17408; budget ~62 GiB after ~12 GiB weights/scratch/margin on a 95 GiB card); MF env overrides
case "$ROW:$(basename $PLAN .pt)" in K3P:DB7) MFD=512;; K3P:F32) MFD=352;; B16P:DB7) MFD=96;; B16P:F32) MFD=96;; *) MFD=64;; esac
KVW=3; [ "$ROW" = B16P ] && KVW=16     # E-0176 p2 (review F1): prefill KV width explicit per arm; 16 = no prefill K3 quantisation
PYTHONPATH=$C:$PYTHONPATH E169_KVW=$KVW E126_BP=0 E169_CHUNK=128 E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=${MF:-$MFD} python -u $C/run176.py --row $ROW --task $TASK --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap 16384 ${NMAX:+--n $NMAX} > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
