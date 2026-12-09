#!/bin/bash
# E-0066 smoke: 2 GSM8K-TRAIN items x 7 configs x {nothink 1024, think 2048} through run66.py (bs 2) -> results/smoke/raw/
# + sanity (truncation identity): 2B bf16 sample and 2B kv2 sample, think, max_new 1024 -> results/smoke/sanity/.
# usage: smoke.sh <gpu> ...   (configs are spread round-robin over the given GPUs)
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0066/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0066/results/smoke
source $C/configs.sh
GPUS=("$@"); k=0
for cfg in "${CONFIGS[@]}"; do
  set -- $cfg; m=$1; c=$2; d=$3; g=${GPUS[$((k % ${#GPUS[@]}))]}; k=$((k+1))
  bash $C/job.sh E-0066-smoke-$m-$c-$d $g "cd $C && python run66.py --model_tag $m --cell $c --decoder $d --mode nothink --max_new 1024 --bs 2 --n 2 --out $R/raw/${m}_${c}_${d}_nothink.jsonl && python run66.py --model_tag $m --cell $c --decoder $d --mode think --max_new 2048 --bs 2 --n 2 --out $R/raw/${m}_${c}_${d}_think.jsonl"
done
for c in bf16 kv2; do
  g=${GPUS[$((k % ${#GPUS[@]}))]}; k=$((k+1))
  bash $C/job.sh E-0066-sanity-2B-$c $g "cd $C && python run66.py --model_tag 2B --cell $c --decoder sample --mode think --max_new 1024 --bs 2 --n 2 --out $R/sanity/2B_${c}_sample_think1024.jsonl"
done
