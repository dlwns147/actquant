#!/bin/bash
# E-0064 registered run: 300 GSM8K TEST verdict ids (E-0063 verdict_draw) x 6 arms (rtn8 weyl8 ef8 ef62 pace48 fp) x
# 2 models (Qwen3.5-4B, Qwen3.5-2B), cap 4096, bs 40 (8 batches, fixed item order), per-item seeded sampler (T 1.0).
# Refuses to launch unless the prereg (v) dev re-check passed (results/dev_recheck/dev_check.json) and the GPUs are free.
# 12 detached jobs, one arm group per GPU, the 4 jobs of a group running at the same time on its GPU:
#   GPU A: rtn8, weyl8 | GPU B: ef8, ef62 | GPU C: pace48, fp     (each for 4B and 2B)
# Co-tenant peaks per GPU (E-0063 measured 4B at bs 40: 15.5-17.5 GiB per arm; 2B smaller, measured in the smoke at
# bs 2 only): about 2 x 17.5 + 2 x 12 = ~60 GiB of 96 GiB.  usage: launch.sh <gpuA> <gpuB> <gpuC>   (default 2 5 7)
GA=${1:-2}; GB=${2:-5}; GC=${3:-7}
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0064/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/full/raw
python -c 'import json,sys; sys.exit(0 if json.load(open("experiments/E-0064/results/dev_recheck/dev_check.json"))["pass"] else 1)' \
  || { echo "prereg (v) dev re-check not passed (results/dev_recheck/dev_check.json): not launching"; exit 1; }
for g in $GA $GB $GC; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
  [ "$used" -lt 1024 ] || { echo "GPU $g busy ($used MiB): not launching"; exit 1; }
done
for spec in "$GA rtn8" "$GA weyl8" "$GB ef8" "$GB ef62" "$GC pace48" "$GC fp"; do
  set -- $spec
  for m in 4B 2B; do
    bash $C/job.sh E-0064-full-$m-$2 $1 "cd $C && python run_eval.py --arm $2 --model \$M$m --model_tag $m --split test --bs 40 --out $R/${m}_$2.jsonl"
  done
done
