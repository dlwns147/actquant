#!/bin/bash
# E-0013 attempt 3: panel prep (6 tasks in parallel CPU jobs) + pilot draws -> merge -> smoke (knap 5.155, 1 item/task) -> timing pilot (4 runs, m=10).
# Run from anywhere; jobs go through the rloop job command.
set -e
cd /login2-data/leesangjun/SJ/actquant/rloop
J="/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0013"
CPU="--gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G"
GPU="--gpus 1 --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60"
PIP="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
CJ=/login2-data/leesangjun/sbatch/actquant/cpu_job.sh
R=/NAS/SJ/actquant/rloop/experiments/E-0013/results
PIDS=()
for t in json_kv kilt_nq kilt_triviaqa kilt_hotpotqa icl_banking77 icl_clinic150; do
  $J $CPU -- bash $CJ "python3 -u tests/rloop/e0013_prep.py $R/fresh/fresh_keys.json $R/panel/part_$t --max_m 100 --tasks $t" & PIDS+=($!)
done
$J $CPU -- bash $CJ "python3 -u tests/rloop/e0013_sample.py draw $R/draws --seed 9001 --budget 5.155 --n 1 --tag pilot_5.155 && python3 -u tests/rloop/e0013_sample.py draw $R/draws --seed 9001 --budget 5.762 --n 1 --tag pilot_5.762 && python3 -u tests/rloop/e0013_mkcfgs.py $R/draws/cfgs_pilot4.json knap:7 knap:13 $R/draws/draws_pilot_5.155.json $R/draws/draws_pilot_5.762.json" & PIDS+=($!)
for p in "${PIDS[@]}"; do wait $p; done
$J $CPU -- bash $CJ "python3 -u tests/rloop/e0013_prep_merge.py $R/panel"
$J $GPU -- bash $CJ "$PIP && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs knap:7 --panel $R/panel/panel_items.jsonl --m 1 --out $R/smoke"
$J $GPU -- bash $CJ "$PIP && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs $R/draws/cfgs_pilot4.json --panel $R/panel/panel_items.jsonl --m 10 --out $R/pilot"
echo CHAIN_DONE
