#!/bin/bash
# One E-0126 job in the tf5 image (copy of E-0098 slurm98.sbatch: same mounts / env chain; E-0126/code first on PYTHONPATH; jobs.jsonl of E-0126).
# Submit with code/sjob126.sh. CMD runs in the container from search_tf5 after `source E-0098/code/env.sh`; $E126C = E-0126/code, $A126 = /SSD/actquant_rloop/E-0126.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126; J=$X/jobs.jsonl
source /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098/code/env_cluster.sh
s=$(date +%s); echo "START $s $(hostname) GPUS=${CUDA_VISIBLE_DEVICES:-}"
GPU=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1); DEV=$(nvidia-smi -L | cut -d '(' -f 2 | awk '{print $2}' | tr -d ')' | paste -s -d, -)
echo "GPU $GPU"
echo "{\"run_id\": \"$RID\", \"event\": \"started\", \"node\": \"$(hostname -s)\", \"gpu_type\": \"$GPU\", \"slurm\": \"${SLURM_JOB_ID}\"}" >> $J
NAME=leesangjun_aqrl_${SLURM_JOB_ID}
trap 'docker rm -f $NAME > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT
docker image inspect $IMAGE > /dev/null 2>&1 || docker load -i $IMAGE_TAR
CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
docker run --rm --name $NAME --gpus "\"device=$DEV\"" --cpuset-cpus $CPUS --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun -e PYTHONDONTWRITEBYTECODE=1 \
  $MOUNTS --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && export E126C=/SSD/actquant_rloop/work/rloop/experiments/E-0126/code A126=/SSD/actquant_rloop/E-0126 TRITON_CACHE_DIR=/tmp/triton && export PYTHONPATH=\$E126C:\$PYTHONPATH && cd \$TF5 && $(echo $CMD64 | base64 -d)" &
wait $!; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"slurm\": \"${SLURM_JOB_ID}\"}" >> $J
exit $rc
