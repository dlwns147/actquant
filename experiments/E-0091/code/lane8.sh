#!/bin/bash
# E-0091 fix round 8 lane (one GPU): the two units that died in cell B with CUDA OOM (w4kv2 on g5, w4kv4 on g4), resumed from raw6 (finished item ids skipped).
# run91d.py now sizes B from the engine's memory model (fit_B) and halves B on OOM. Never finalizes.
E91=/SSD/actquant_rloop/work/rloop/experiments/E-0091; R=/SSD/actquant_rloop/E-0091/raw6; G=$CUDA_VISIBLE_DEVICES; rc=0
for x in w4kv2 w4kv4; do
  echo "[lane8 g$G] $(date -u +%T) start dense:$x"
  (source $E91/code/env_dense6.sh; cd $TF5; timeout 9000 python -u $E91/code/run91d.py --arm $x --out $R --sel rest --B 72 --mem_gib 88)
  r=$?; echo "[lane8 g$G] $(date -u +%T) end dense:$x rc=$r"; [ $r = 0 ] || rc=1
done
exit $rc
