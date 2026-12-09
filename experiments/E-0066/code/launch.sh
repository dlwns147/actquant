#!/bin/bash
# E-0066 registered run: 100 GSM8K TRAIN items (results/items.json) x 7 configs (configs.sh: 4B bf16 sample / greedy,
# 2B bf16 sample / greedy, 2B w3 / kv2 / rtn8 sample); each job: nothink (max_new 1024) then think (max_new 32768; caps
# 4K / 8K / 16K read by truncation), bs 50. One detached job per config. GPU layout (5 assigned GPUs):
#   G1: 4B bf16 sample | G2: 4B bf16 greedy | G3: 2B bf16 sample + 2B bf16 greedy | G4: 2B w3 + 2B kv2 | G5: 2B rtn8
# usage: launch.sh G1 G2 G3 G4 G5   (default 0 1 3 4 6)
G=(${@:-0 1 3 4 6})
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0066/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0066/results/full/raw
for g in "${G[@]}"; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
  [ "$used" -lt 1024 ] || { echo "GPU $g busy ($used MiB): not launching"; exit 1; }
done
source $C/configs.sh
GPU=( ${G[0]} ${G[1]} ${G[2]} ${G[2]} ${G[3]} ${G[3]} ${G[4]} )
for k in "${!CONFIGS[@]}"; do
  set -- ${CONFIGS[$k]}; m=$1; c=$2; d=$3
  bash $C/job.sh E-0066-full-$m-$c-$d ${GPU[$k]} "cd $C && python run66.py --model_tag $m --cell $c --decoder $d --mode nothink --max_new 1024 --bs 50 --out $R/${m}_${c}_${d}_nothink.jsonl && python run66.py --model_tag $m --cell $c --decoder $d --mode think --max_new 32768 --bs 50 --out $R/${m}_${c}_${d}_think.jsonl"
done
