#!/bin/bash
# E-0022 phase 1: step 0 (CPU build) -> one-item smoke (knap:7, m=1, P1) + archived replay sanity (knap:7, 20 HELMET-200 items), via the job command.
cd /login2-data/leesangjun/SJ/actquant/rloop
J="/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0022"
RES=/NAS/SJ/actquant/rloop/experiments/E-0022/results
CJ=/login2-data/leesangjun/sbatch/actquant/cpu_job.sh
$J --name step0 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash $CJ "python3 -u tests/rloop/e0013b_build.py $RES --max_m 100" || { echo step0 failed; exit 1; }
GPU="--gpus 1 --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60"
PIP="export LONGBENCH_MAXLEN=16384 && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
$J --name smoke $GPU -- bash $CJ "$PIP && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs knap:7 --panel $RES/panel/panel_items.jsonl --m 1 --out $RES/smoke" &
$J --name replay $GPU -- bash $CJ "$PIP && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs knap:7 --replay 20 --out $RES/replay" &
wait
