#!/bin/bash
#SBATCH --job-name=aqrl_20261203-224742_8b64b0_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/jobs/20261203-224742_8b64b0_cpu_job.log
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
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs /NAS/SJ/actquant/rloop/experiments/E-0013/results/draws/cfgs_pilot4.json --panel /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl --m 10 --out /NAS/SJ/actquant/rloop/experiments/E-0013/results/pilot'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
