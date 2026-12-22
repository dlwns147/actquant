#!/bin/bash
# One E-0186 run186.py job on a Slurm GPU in the tf5 image (pattern: E-0185 slurm185.sbatch). Env: RID, TAG, ARGS (run186.py args with
# /work paths). Work dir = /data-store1/.../E-0186 mounted at /work (code copied there by sjob186.sh); models from /data-store1 (ro).
# Admin 12-21: the Slurm log is written on the node's /local-data and copied to FINAL_LOG once at exit.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0186/jobs.jsonl
IMAGE=actquant:tf5-gs15; IMAGE_TAR=/data-store1/leesangjun/images/actquant_tf5_261208.tar
A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0186; HF=/data-store1/leesangjun/SSD/huggingface
s=$(date +%s); echo "START $s $(hostname)"
GPUFLAG=(--gpus "\"device=$(nvidia-smi -L | cut -d '(' -f 2 | awk '{print $2}' | tr -d ')' | paste -s -d, -)\""); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "{\"run_id\": \"$RID\", \"event\": \"started\", \"where\": \"slurm $(hostname -s)\", \"gpu\": \"$GPU\", \"at\": \"$(date -Iseconds)\"}" >> $J
NAME=leesangjun_aqrl_${SLURM_JOB_ID}
copy_log() { docker rm -f $NAME > /dev/null 2>&1; L=/local-data/user-data/$USER/job_${SLURM_JOB_ID}/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out; [ -n "${FINAL_LOG:-}" ] && [ -f "$L" ] && cp "$L" "$FINAL_LOG"; }
trap copy_log EXIT
trap 'exit 143' TERM INT
docker image inspect $IMAGE > /dev/null 2>&1 || docker load -i $IMAGE_TAR
CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
docker run --rm --name $NAME "${GPUFLAG[@]}" --cpuset-cpus $CPUS --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=NO -e E186_MODELS=/models -e CODE=${CODE:-code} -v $A:/work -v $HF/Qwen/Qwen3.5-4B:/models/Qwen3.5-4B:ro \
  -v $HF/ibm-granite/granite-4.0-h-1b-base:/models/granite-4.0-h-1b-base:ro -v $HF/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16:/models/NVIDIA-Nemotron-3-Nano-4B-BF16:ro \
  -v $HF/Qwen/Qwen3.5-9B:/models/Qwen3.5-9B:ro -v $HF/nvidia/NVIDIA-Nemotron-Nano-9B-v2:/models/NVIDIA-Nemotron-Nano-9B-v2:ro \
  --entrypoint bash $IMAGE -c "mkdir -p /work/logs /work/out && cd /work/${CODE:-code} && python -u run186.py $ARGS > /work/logs/$TAG.log 2>&1" &
wait $!; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"done\", \"where\": \"slurm $(hostname -s)\", \"gpu\": \"$GPU\", \"rc\": $rc, \"wall_s\": $((e-s)), \"at\": \"$(date -Iseconds)\"}" >> $J
exit $rc
