#!/bin/bash
# E-0043 launcher: bash code/run.sh <stage>   (run from anywhere; submits through the rloop job command)
R=/login2-data/leesangjun/SJ/actquant/rloop; E=$R/experiments/E-0043/results; T=tests/rloop
JOB="/usr/bin/python3 -m rloop --root $R job --exp E-0043"
A100="--slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60"
PIP="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
cd $R
case "$1" in
smoke)   # one real item end to end: screen on 1 window per draw + 1 gate item, one pool config on 1 judge item, aligned arm on 1 item
  $JOB $A100 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u $T/e0043_screen.py --out $E/smoke --n_doc 1 --n_gate 1 && python3 -u $T/e0043_judge.py --arm pool:0 --split judge --start 0 --n 1 --out $E/smoke/pool0.jsonl && python3 -u $T/e0043_judge.py --arm fp16_aligned --split judge --start 0 --n 1 --out $E/smoke/fp16_aligned.jsonl" ;;
stage1)  # one-item checks (pool config + aligned arm on judge item 0, written to smoke/), then screens + gate + frozen pairs, then the known-answer pair on 100 calibration items (j 100..199)
  $JOB $A100 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u $T/e0043_judge.py --arm pool:0 --split judge --start 0 --n 1 --out $E/smoke/pool0.jsonl && python3 -u $T/e0043_judge.py --arm fp16_aligned --split judge --start 0 --n 1 --out $E/smoke/fp16_aligned.jsonl && python3 -u $T/e0043_screen.py --out $E/stage1 && python3 -u $T/e0043_judge.py --arm sanity_v2 --pairs $E/stage1/pairs.json --split calibration --start 100 --n 100 --out $E/rows/sanity_v2.jsonl && python3 -u $T/e0043_judge.py --arm sanity_v8 --pairs $E/stage1/pairs.json --split calibration --start 100 --n 100 --out $E/rows/sanity_v8.jsonl" ;;
judge)   # $2 = arm, $3 = n items (judge split from item 0)
  $JOB $A100 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u $T/e0043_judge.py --arm $2 --pairs $E/stage1/pairs.json --split judge --start 0 --n $3 --out $E/rows/$(echo $2 | tr ':' '_').jsonl" ;;
calib)   # $2 = arm: calibration-split rows (gate items j 0..19) for a pair member
  $JOB $A100 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u $T/e0043_judge.py --arm $2 --pairs $E/stage1/pairs.json --split calibration --start 0 --n 20 --out $E/rows/calib_$(echo $2 | tr ':' '_').jsonl" ;;
esac
