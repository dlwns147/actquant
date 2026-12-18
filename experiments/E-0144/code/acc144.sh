#!/bin/bash
# COPY of E-0128/code/p52acc.sh (MODE J only; same env, code52/run131.py, items, cap 16384, engine settings, score121), outputs under /SSD/actquant_rloop/E-0144/acc.
# usage: acc144.sh <gpu> <TAG> <plan.pt> <state_bytes> <seeds> [extra run131 args, e.g. --n 16]
G=$1; TAG=$2; PLAN=$3; BYTES=$4; KS=$5; shift 5; X=/SSD/actquant_rloop/E-0132; R=/SSD/actquant_rloop/E-0128; OUT=/SSD/actquant_rloop/E-0144/acc
cd $X || exit 1; mkdir -p $OUT /SSD/actquant_rloop/E-0144/logs; export CUDA_VISIBLE_DEVICES=$G
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 300 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
( source $R/code125/env128a.sh; export PYTHONPATH=$R/code52:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton144a_${G}
  export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E132_LS=0 PYTHONDONTWRITEBYTECODE=1
  python -u $R/code52/run131.py --kv K3 --state $TAG --s32 $PLAN --state-bytes $BYTES --mb 0 --res $R/code125/reservation.json --items items/fresh120_p12.json \
     --k $KS --cap 16384 --max-seqs 128 --util 0.85 --out $OUT --tag $TAG "$@" && \
  ( source $R/code125/env128as.sh; PYTHONDONTWRITEBYTECODE=1 python $R/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) )
rc=$?; rm -rf /tmp/triton144a_${G}; exit $rc
