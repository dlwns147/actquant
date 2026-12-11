#!/bin/bash
# usage: run_phase.sh <phase> [allocs]  -- submits one A100 job through the rloop job wrapper (foreground)
PHASE=$1; ALLOCS=${2:-0}
cd /login2-data/leesangjun/SJ/actquant/rloop
exec /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0035 --gpus 1 --name "t19_${PHASE}_${ALLOCS//,/_}" \
  --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60 --slurm=--cpus-per-task=4 -- \
  bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "set -o pipefail && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -B -u tests/rloop/t19_gap.py --phase ${PHASE} --allocs ${ALLOCS} --out /NAS/SJ/actquant/rloop/experiments/E-0035/results/raw"
