#!/bin/bash
# serve169c.sh NAME PLANFILE SEED ITEMS OUTDIR : selector run on p1's 128-token chunk path (E126_BP=0 E169_CHUNK=128), one prompt per prefill forward. Run after env168e.sh.
NAME=$1; PLAN=$2; SEED=$3; ITEMS=$4; OUT=$5; X=/SSD/actquant_rloop/E-0168; P=/SSD/actquant_rloop/E-0172; C=/SSD/actquant_rloop/E-0172/code/p2; GPU=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 5; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
PYTHONPATH=/SSD/actquant_rloop/E-0169/p1:$PYTHONPATH E126_BP=0 E169_CHUNK=128 E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=${MF:-512} python -u $C/run169selc.py --row K3P --task sel --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap 16384 > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
