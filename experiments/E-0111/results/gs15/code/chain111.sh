#!/bin/bash
# E-0111 production chain on ONE GPU: for each arm given, MATH + ZebraLogic (bins < 8K and 8-16K, k 0 / 1) then RULER-hard 8K / 16K / 32K.
#   bash chain111.sh <arm> [<arm> ...]       (rows -> $X111/prod; logs per step -> $X111/logs/chain_<arm>_<contest>.log)
set -u
cd $X111
for arm in "$@"; do
  python $E111C/run111.py --arm $arm --contest math --out $X111/prod --max-seqs 96 > $X111/logs/chain_${arm}_math.log 2>&1; echo "STEP $arm math rc $?"
  for L in 8k 16k 32k; do
    python $E111C/run111.py --arm $arm --contest ruler_$L --out $X111/prod --max-seqs 32 > $X111/logs/chain_${arm}_ruler_$L.log 2>&1; echo "STEP $arm ruler_$L rc $?"
  done
done
