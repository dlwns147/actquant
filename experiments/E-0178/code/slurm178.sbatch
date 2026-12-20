#!/bin/bash
# One E-0178 job in the tf5 image (copy of E-0098 slurm98.sbatch; writes E-0178/jobs.jsonl). RID, CMD64, NGPU via env.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098; J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0178/jobs.jsonl
source $X/code/env_cluster.sh
if [ "${SPAWN_N:-0}" -gt 0 ]; then       # first scoring worker: start SPAWN_N more workers of the same queue (claims make them share it); children spawn none
  XX=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0178
  for i in $(seq 1 $SPAWN_N); do
    CID=$(RID=${RID}-w$i SPAWN_N=0 CMD64=$CMD64 sbatch --parsable --export=ALL -p RTXPro6000 -q normal -J aqrl_${RID}-w$i -o $XX/results/logs/${RID}-w$i.log $XX/code/slurm178.sbatch)
    echo "{\"run_id\": \"${RID}-w$i\", \"launched\": \"$(date -Is)\", \"where\": \"slurm\", \"gpus\": 1, \"gpu_type\": \"RTXPro6000\", \"log\": \"$XX/results/logs/${RID}-w$i.log\", \"status\": \"running\", \"eta\": \"\"}" >> $J
    echo "{\"run_id\": \"${RID}-w$i\", \"event\": \"submitted\", \"job_id\": \"$CID\"}" >> $J
  done
fi
s=$(date +%s); echo "START $s $(hostname) GPUS=${CUDA_VISIBLE_DEVICES:-}"
GPUFLAG=(); GPU=none
if [ -n "${SLURM_JOB_GPUS:-}" ]; then GPU=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1); GPUFLAG=(--gpus "\"device=$(nvidia-smi -L | cut -d '(' -f 2 | awk '{print $2}' | tr -d ')' | paste -s -d, -)\""); fi
echo "GPU $GPU"
echo "{\"run_id\": \"$RID\", \"event\": \"started\", \"node\": \"$(hostname -s)\", \"gpu_type\": \"$GPU\"}" >> $J
NAME=leesangjun_aqrl_${SLURM_JOB_ID}
trap 'docker rm -f $NAME > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT
docker image inspect $IMAGE > /dev/null 2>&1 || docker load -i $IMAGE_TAR
CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
docker run --rm --name $NAME "${GPUFLAG[@]}" --cpuset-cpus $CPUS --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun -e PYTHONDONTWRITEBYTECODE=1 \
  $MOUNTS --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd \$TF5 && $(echo $CMD64 | base64 -d)" &
wait $!; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $J
exit $rc
