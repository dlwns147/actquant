#!/bin/bash
# readability gate: FP16 + s0le at cap idx 0,3,6 on the first 32 bundles
cd /login2-data/leesangjun/SJ/actquant/rloop
PIP="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
for cfg in "fp16 fp16" "s0le 4.548" "s0le 5.155" "s0le 5.762"; do set -- $cfg
  nohup setsid /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0032 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u tests/rloop/t17_passage_order.py --arm $1 --budget $2 --seed 95 --start 0 --end 32 --out experiments/E-0032/results/gate" > /dev/null 2>&1 &
done
