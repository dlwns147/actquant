#!/bin/bash
# float16 reference (audit round 0, issue 1): FP16 architecture in float16 on the frozen bundles; 0-32 = readability gate, rest used only if the gate passes
cd /login2-data/leesangjun/SJ/actquant/rloop
PIP="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
OUT=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0032/results/ref_fp16
mkdir -p $OUT
for r in "0 32" "32 64" "64 96" "96 128"; do set -- $r
  nohup setsid /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0032 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u tests/rloop/t17_passage_order_v2.py --arm fp16 --budget fp16 --dtype float16 --seed 95 --start $1 --end $2 --out $OUT" > /dev/null 2>&1 &
done
