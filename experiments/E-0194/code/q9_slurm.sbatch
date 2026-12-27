#!/bin/bash
# q9_slurm.sbatch (= E-0194 slurm194cmd.sbatch, two changes: cwd E-0098 with env.sh alone; pileval cache mounted read-only). One command (env CMD) on a Slurm GPU in the tf5 image.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098
source $X/code/env_cluster.sh
s=$(date +%s); echo "START $s $(hostname)"
GPUFLAG=(--gpus "\"device=$(nvidia-smi -L | cut -d '(' -f 2 | awk '{print $2}' | tr -d ')' | paste -s -d, -)\""); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); echo "GPU $GPU"
NAME=leesangjun_aqrl_${SLURM_JOB_ID}
copy_log() { docker rm -f $NAME > /dev/null 2>&1; L=/local-data/user-data/$USER/job_${SLURM_JOB_ID}/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out; [ -n "${FINAL_LOG:-}" ] && [ -f "$L" ] && cp "$L" "$FINAL_LOG"; }
trap copy_log EXIT
trap 'exit 143' TERM INT
docker image inspect $IMAGE > /dev/null 2>&1 || docker load -i $IMAGE_TAR
CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
docker run --rm --name $NAME "${GPUFLAG[@]}" --cpuset-cpus $CPUS --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun -e PYTHONDONTWRITEBYTECODE=1 -e SLURM_JOB_ID=$SLURM_JOB_ID \
  $MOUNTS -v /data-store1/leesangjun/SSD/hf_home/datasets:/SSD/hf_datasets:ro --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && export TRITON_CACHE_DIR=/tmp/triton_\$SLURM_JOB_ID && $CMD" &
wait $!; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
exit $rc
