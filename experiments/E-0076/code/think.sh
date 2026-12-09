#!/bin/bash
# think.sh <gpu> <arm>...: endpoint 2 (thinking, sampled, 16K, bs 50) for each arm in order, one lane on one GPU.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0076 || exit 1
G=$1; shift; mkdir -p results/raw/gsm
for arm in "$@"; do
  bash code/step.sh E-0076-think-$arm $G "python code/gsm76.py --arm $arm --runs think:sample:16384 --bs 50 --out results/raw/gsm"
done
