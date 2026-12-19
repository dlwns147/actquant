#!/bin/bash
# serve164.sh ROW TAG ITEMS CAP [EXTRA_ENV...]: serving smoke run on the GPU given by CUDA_VISIBLE_DEVICES (inside aqrl_main; NO rows written, NO scoring read). Polls device and process memory every second.
ROW=$1; TAG=$2; ITEMS=$3; CAP=$4; X=/SSD/actquant_rloop/E-0164; OUT=$X/smoke/$TAG; mkdir -p $OUT; GPU=${CUDA_VISIBLE_DEVICES:-0}
( while true; do echo "$(date +%s) $(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits) | $(nvidia-smi -i $GPU --query-compute-apps=used_memory --format=csv,noheader,nounits | tr '\n' ' ')"; sleep 1; done ) > $OUT/mem.log 2>/dev/null &
PP=$!; cd ${TF5:-$X}
E98T_MARGIN=4 E126_S=1 E126_AUTO=${AUTOSPEC:-$X/eng/auto159.json:auto_max} E93_MF=512 E126_SEED=${E126_SEED:-7163000} python -u $X/eng/e126/run126.py --row $ROW --name $TAG --out $OUT --items $ITEMS --n 0 --cap $CAP ${BARG:+--B $BARG} --no-rows > $OUT/run.log 2>&1
rc=$?; kill $PP; exit $rc
