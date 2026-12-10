#!/bin/bash
# build.sh <key> : both W4 g128 builds (awqonly = --clip none, awqclipstd = --clip std) of one model, sequentially, on the visible GPU.
source /SSD/actquant_rloop/work/rloop/experiments/E-0095/code/env.sh
cd $E95 || exit 1; K=$1; M=${MP[$K]}
for pair in "awqonly none" "awqclipstd std"; do set -- $pair
  [ -f $QROOT/$K/w4-$1/w4.safetensors ] && { echo "have $K $1"; continue; }
  python code/awqclip95.py --bits 4 --group 128 --clip $2 --model $M --outdir $QROOT/$K/w4-$1 --meta results/qweights/$K-w4-$1.json || exit 1
done
