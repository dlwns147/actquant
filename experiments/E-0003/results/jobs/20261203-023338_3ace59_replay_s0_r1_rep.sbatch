#!/bin/bash
#SBATCH --job-name=fl_20261203-023338_3ace59_replay_s0_r1_rep
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0003/results/jobs/20261203-023338_3ace59_replay_s0_r1_rep.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0003_replay.py --seed 0 --rounds 1 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0003/results/replay_s0_r1_rep.json'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
