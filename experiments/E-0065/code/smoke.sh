#!/bin/bash
# Smoke: 2 dev items, 256-token cap, every arm greedy + kv2 / kv16 sampled, through run65.py -> results/smoke/raw/
source /SSD/actquant_rloop/work/rloop/experiments/E-0065/code/env.sh
cd $E65
for arm in kv16 kv3 kv2 kv2_taylor kv2_exact fp_inject rot2; do
  python code/run65.py --arm $arm --decoder greedy --n 2 --bs 2 --max_new_tokens 256 --out results/smoke/raw/${arm}_greedy.jsonl || exit 1
done
for arm in kv16 kv2; do
  python code/run65.py --arm $arm --decoder sampled --n 2 --bs 2 --max_new_tokens 256 --out results/smoke/raw/${arm}_sampled.jsonl || exit 1
done
