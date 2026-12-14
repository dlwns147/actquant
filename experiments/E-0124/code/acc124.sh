#!/bin/bash
# E-0124 p1 step 4: one accuracy job = one seed. acc124.sh <tag> <seed> <run121 args...> (cwd /SSD/actquant_rloop/E-0124; 120 pilot items = 120 requests, cap 16384, sampling as E-0121 run121 (seed 64000 + idx + k)).
# s32 plans: rows never recycle (120 requests x 3 slot groups < ROWS 520); rows_hwm / recycles are in the timing line. Then scored with score121 -> acc/m<M>/pu_<tag>_k<seed>.jsonl
TAG=$1; K=$2; shift 2; ARGS="$*"; M=$(echo "$ARGS" | sed 's/.*--mb \([0-9]*\).*/\1/'); O=acc/m$M; mkdir -p $O
case "$ARGS" in *--s32*) export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1;; esac
export TRITON_CACHE_DIR=/tmp/triton124_acc_$K
python -u code/run121.py $ARGS --items items/pilot118.json --k $K --cap 16384 --max-seqs 128 --util 0.85 --out $O --tag ${TAG}_k$K || exit 1
rm -rf $O/e67_*
(source code/env124s.sh; cd /SSD/actquant_rloop/E-0124 && python code/score121.py $O/${TAG}_k${K}_pm.jsonl --out $O/pu_${TAG}_k$K.jsonl) 2>&1 | tail -1
