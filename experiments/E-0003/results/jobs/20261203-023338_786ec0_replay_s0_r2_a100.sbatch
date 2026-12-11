#!/bin/bash
#SBATCH --job-name=fl_20261203-023338_786ec0_replay_s0_r2_a100
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0003/results/jobs/20261203-023338_786ec0_replay_s0_r2_a100.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=A100-80GB
#SBATCH --qos=add_hpgpu
#SBATCH --exclude=n65,n84,n49,n80,n60
#SBATCH --cpus-per-task=4
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0003_replay.py --seed 0 --rounds 2 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0003/results/replay_s0_r2_a100.json'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
