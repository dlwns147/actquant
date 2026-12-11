#!/bin/bash
# E-0022 phase 1 (resumed after the engine restart killed run_phase1.sh; step-0 Slurm job 1714738 kept running):
# replay sanity now; smoke on P1 once step 0 has written results/panels.json with checks_ok.
cd /login2-data/leesangjun/SJ/actquant/rloop
J="/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0022"
RES=/NAS/SJ/actquant/rloop/experiments/E-0022/results; HRES=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results
CJ=/login2-data/leesangjun/sbatch/actquant/cpu_job.sh
GPU="--gpus 1 --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60"
PIP="export LONGBENCH_MAXLEN=16384 && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
if [ "$1" != "smoke_only" ]; then
  $J --name replay $GPU -- bash $CJ "$PIP && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs knap:7 --replay 20 --out $RES/replay" &
fi
while [ ! -f $HRES/panels.json ]; do sleep 120; done
python3 -c "import json,sys; sys.exit(0 if json.load(open('$HRES/panels.json')).get('checks_ok') else 1)" || { echo "step0 checks failed"; wait; exit 1; }
$J --name smoke $GPU -- bash $CJ "$PIP && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs knap:7 --panel $RES/panel/panel_items.jsonl --m 1 --out $RES/smoke"
wait
