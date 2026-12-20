#!/bin/bash
# pace177.sh TAG TASK SEED ITEMS OUTDIR : PACE-4/8 native path (E-0160 pace.sh: run131r.py + fqpace_r.py, prompt cut every 256, INT8 prompt k/v, rounding every 8 tokens), fp32 scales (PACE_SCALE=fp32), state bytes 10,911,744, K3 g128 KV, cap 16,384; seed = SEED + idx (--seed-base SEED --k 0). GPU via CUDA_VISIBLE_DEVICES.
TAG=$1; TASK=$2; SEED=$3; ITEMS=$4; OUT=$5; X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128; mkdir -p $OUT
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton177pa_$CUDA_VISIBLE_DEVICES} PYTHONPATH=$X/code/pace:$R/code52:/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E160_CHUNK=256 PACE_SCALE=fp32
python -u $X/code/pace/run131r.py --kv K3 --state PACE48 --state-bytes 10911744 --mb 0 --res $R/code125/reservation.json --items $ITEMS --k 0 --seed-base $SEED --cap ${CAP:-16384} --max-seqs 128 --util 0.85 --out $OUT --tag $TAG ${NMAX:+--n $NMAX} > $OUT/$TAG.run.log 2>&1
