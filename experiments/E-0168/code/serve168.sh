#!/bin/bash
# serve168.sh NAME PLANFILE TASK SEED ITEMS OUTDIR [CAP] [extra run168 args]: score / time one (plan, task, seed) on one GPU (CUDA_VISIBLE_DEVICES) with the reference-codec engine.
# Resumable: rows already in OUTDIR/NAME.jsonl are skipped. Polls device memory every second into OUTDIR/NAME.mem.log. Run inside aqrl_main after `source env168e.sh` (job168.sh does).
NAME=$1; PLAN=$2; TASK=$3; SEED=$4; ITEMS=$5; OUT=$6; CAP=${7:-16384}; shift 7 2>/dev/null; X=/SSD/actquant_rloop/E-0168; GPU=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 1; done ) > $OUT/$NAME.mem.log 2>/dev/null &
PP=$!
[ "$TASK" = ruler ] && { export E126_BPMAX=${E126_BPMAX:-1}; MF=${MF:-64}; }     # RULER prompts are up to 33K tokens: one prompt per batched prefill, 64 KV rows
E168_PLAN=$PLAN E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=${MF:-512} python -u $X/code/run168.py --row K3P --task $TASK --seed $SEED --name $NAME --out $OUT --items $ITEMS --cap $CAP "$@" > $OUT/$NAME.run.log 2>&1
rc=$?; kill $PP; exit $rc
