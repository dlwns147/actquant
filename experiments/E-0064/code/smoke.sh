#!/bin/bash
# E-0064 smoke (smoke3 = exec_2 fixed scorer + sampler; smoke2 superseded, the first smoke ran T 0.6 code): 2 GSM8K-TRAIN dev items x 6 arms x 2 models through the production runner (cap 4096, bs 2), written to
# results/smoke/raw/. Same arm-group-per-GPU layout as launch.sh.  usage: smoke.sh <gpuA> <gpuB> <gpuC>
GA=${1:-2}; GB=${2:-5}; GC=${3:-7}
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0064/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/smoke/raw
for spec in "$GA rtn8" "$GA weyl8" "$GB ef8" "$GB ef62" "$GC pace48" "$GC fp"; do
  set -- $spec
  for m in 4B 2B; do
    bash $C/job.sh E-0064-smoke3-$m-$2 $1 "cd $C && python run_eval.py --arm $2 --model \$M$m --model_tag $m --split train --n 2 --bs 2 --out $R/${m}_$2.jsonl"
  done
done
