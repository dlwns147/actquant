#!/bin/bash
#SBATCH --job-name=fl_20261203-063638_66703e_e13_replay_det
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/jobs/20261203-063638_66703e_e13_replay_det.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=A100-80GB
#SBATCH --qos=add_hpgpu
#SBATCH --exclude=n65,n84,n49,n80,n60
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0013_score.py --cfgs knap:7,7,7 --logits_off_cfgs knap7_rep2 --tasks json_kv --replay 3 --out /NAS/SJ/actquant/rloop/experiments/E-0013/results/replay_det'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
