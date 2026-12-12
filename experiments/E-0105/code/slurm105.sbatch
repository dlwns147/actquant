#!/bin/bash
# One E-0105 job (copy of E-0100 slurm100.sbatch; PYTHONPATH + E-0105 code) in the tf5 image. Submit with code/sjob.sh (it passes RID and CMD64 and writes the jobs.jsonl lines). CMD runs in the container from search_tf5 after `source code/env.sh`.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0105; J=$X/jobs.jsonl
source $X/../E-0098/code/env_cluster.sh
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
  $MOUNTS --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && export PYTHONPATH=/SSD/actquant_rloop/work/rloop/experiments/E-0105/code:/SSD/actquant_rloop/work/rloop/experiments/E-0100/code:\$PYTHONPATH && cd \$TF5 && $(echo $CMD64 | base64 -d)" &
wait $!; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $J
exit $rc
