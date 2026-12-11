#!/bin/bash
# Round-1 CPU reruns (after audit round 0): known-answer checks + sensitivity grid, all through the rloop job command.
J="/login2-data/leesangjun/SJ/actquant/rloop/.venv/bin/python -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0009"
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results
CPU="--gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G"
cd /login2-data/leesangjun/SJ/actquant/rloop
$J $CPU --name known_r1 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/e0009_known.py --manifest $X/design/manifest.json --out $X/design/known_answer.json --B 500" > $X/design/known_r1.submit.out 2>&1 &
for b in 5.155 5.762; do
  for cd in null:0 raw:10 knee:2 knee:5 knee:10 knee:20 knee:40; do
    c=${cd%%:*}; d=${cd##*:}
    $J $CPU --name sim_${b}_${c}_${d} -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/e0009_sim.py --manifest $X/design/manifest.json --budget $b --cond $c --delta $d --reps 100 --B 500 --procs 4 --out $X/sim/sim_${b}_${c}_${d}.json" > $X/sim/sim_${b}_${c}_${d}.submit.out 2>&1 &
  done
done
wait
