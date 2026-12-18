#!/bin/bash
# E-0157 p1: regenerate the token-local gradient g^loc (E-0154 grad154.py, unchanged) for streams 0-3 into E-0157/out/g. usage: chaing157.sh <gpu>
GPU=$1; R=/SSD/actquant_rloop/E-0157
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; cd $R || exit 1
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $R/out/g
for K in 0 1 2 3; do
  [ -e $R/out/g/gloc_s$K.pt ] && continue
  echo START s$K $(date +%s); python3 -u code/grad154.py --stream $R/data/stream$K.pt --T 16384 --out $R/out/g --tag s$K --skip-full; rc=$?; echo EXIT s$K $rc $(date +%s)
  [ $rc = 0 ] || exit $rc
done
