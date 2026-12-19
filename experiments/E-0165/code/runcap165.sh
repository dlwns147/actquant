#!/bin/bash
# E-0165 capture worker (container aqrl_main). usage: runcap165.sh <gpu> "<trace list>" [extra args for the FIRST trace only]
GPU=$1; LIST="$2"; EXTRA="$3"; R=/SSD/actquant_rloop/E-0165
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $R || exit 1
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1
unset P68_NOKV; export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p $R/cap
for k in $LIST; do
  s=$(date +%s); echo "START $s $(hostname) GPUS=$GPU trace $k"
  python3 -u $R/code/cap165.py --out $R/out/cap_t$k --stream $R/streams/stream$k.pt --capdir $R/cap --tag t$k $EXTRA; rc=$?
  e=$(date +%s); echo "EXIT $rc $e trace $k"
  echo "{\"run_id\": \"E-0165-p2-cap-t$k\", \"event\": \"end\", \"rc\": $rc, \"t\": $e, \"gpu\": $GPU}" >> $R/jobs.jsonl
  EXTRA=""
done
