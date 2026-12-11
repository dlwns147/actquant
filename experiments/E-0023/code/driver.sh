#!/bin/bash
# E-0023 driver (login node, detached): smoke job -> field check -> four full 600-item runs in parallel, each through the rloop job command.
set -u
R=/login2-data/leesangjun/SJ/actquant/rloop; E=/NAS/SJ/actquant/rloop/experiments/E-0023; H=$R/experiments/E-0023
cd $R
JOB="/usr/bin/python3 -m rloop --root $R job --exp E-0023 --gpus 1"
SL="--slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60 --slurm=--cpus-per-task=4"
PIP="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
PANEL=../rloop/experiments/E-0013/results/panel/panel_items.jsonl
echo "[driver] $(date) smoke start" >> $H/results/driver.log
$JOB --name smoke $SL -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && cp $E/results/prep/cfg_grid344.json /tmp/t12_grid_smoke.json && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs /tmp/t12_grid_smoke.json --panel $PANEL --tasks json_kv --m 1 --out /tmp/t12_grid_smoke_out && mkdir -p $E/results/smoke && cp -r /tmp/t12_grid_smoke_out/. $E/results/smoke/ ; rm -rf /tmp/t12_grid_smoke_out /tmp/t12_grid_smoke.json" >> $H/results/driver.log 2>&1
if ! python3 $H/code/check_smoke.py $H/results/smoke >> $H/results/driver.log 2>&1; then echo "[driver] $(date) SMOKE FAILED; full runs not started" >> $H/results/driver.log; exit 1; fi
echo "[driver] $(date) smoke passed; launching full runs" >> $H/results/driver.log
for c in grid344 knap7 grid89 knap13; do
  nohup setsid $JOB --name full_$c $SL -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs $E/results/prep/cfg_$c.json --panel $PANEL --m 100 --out $E/results/runs/$c" > /dev/null 2>&1 &
  sleep 2
done
echo "[driver] $(date) launched 4 full runs" >> $H/results/driver.log
