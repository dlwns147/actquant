#!/bin/bash
# kjob194.sh NAME "CMD": sjobcmd194q.sh through the kit's kjob (cluster rule: a job uses nothing on /login2-data; kjob gives it a copy of the project). Same container paths, env, image and command as slurm194cmd.sbatch; outputs go to /SSD/actquant_rloop = the storage disk. env PART QOS EXCL
set -eu
P=/login2-data/leesangjun/SJ/actquant/rloop; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop; H=/data-store1/leesangjun/SSD/huggingface; W=/SSD/actquant_rloop
exec kjob -J aqrl_E-0194-slurm-$1 -p ${PART:-L40S,RTXPro6000} -q ${QOS:-normal} ${EXCL:+--exclude=$EXCL} ${NICE:+--nice=$NICE} -N 1 -n 1 --gres=gpu:1 --cpus-per-task=8 --mem=96G \
  --image actquant:tf5-gs15=/data-store1/leesangjun/images/actquant_tf5_261208.tar --mount $A:$W --mount $H:/SSD/huggingface --mount $H/Qwen/Qwen3.5-4B:$W/models/Qwen/Qwen3.5-4B \
  --mount $P:$W/work/rloop --mount $A/E-0098/search_tf5:$W/work/search_tf5 --mount $A/E-0067/results:$W/work/rloop/experiments/E-0067/results \
  --env E168_PLAN=$W/E-0183/plans/HX1017.pt --env PYTHONDONTWRITEBYTECODE=1 \
  -- bash -c "cd $W/work/rloop/experiments/E-0098 && source code/env.sh && cd $W/E-0191 && source $W/E-0187/code/env187.sh && export TRITON_CACHE_DIR=/tmp/triton_\$SLURM_JOB_ID && $2"
