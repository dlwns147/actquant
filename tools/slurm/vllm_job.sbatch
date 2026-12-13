#!/bin/bash
# vLLM 0.35 fake-quant job on the Slurm RTXPro6000 pool (same GPU type as gs15). Image actquant:tf5-gs15 (Ubuntu 24.04,
# /usr/bin/python3.12) + the gs15 vLLM venv copied to $ASSETS/venvs/vllm, which the mount puts at the gs15 path
# /SSD/actquant_rloop/venvs/vllm, so every env*v.sh of gs15 runs unchanged. Also copied: work/e108_code,
# models/q35_4b_w4awqclipstd_bf16. Submit: sbatch -J aqrl_<E>_<rid> -p RTXPro6000 -q normal --export=ALL,E=<E>,RID=<rid>,ENVF=<env file>,CMD64=<base64 cmd> tools/slurm/vllm_job.sbatch
# Inside: cwd /SSD/actquant_rloop/<E> (= $ASSETS/<E>), `source code/$ENVF`, then CMD. End line -> $ASSETS/<E>/jobs.jsonl and the project's experiments/<E>/jobs.jsonl.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -o /data-store1/leesangjun/SSD/SJ/actquant_rloop/slurm_logs/%x_%j.out
PROJ=/login2-data/leesangjun/SJ/actquant/rloop
ASSETS=/data-store1/leesangjun/SSD/SJ/actquant_rloop
HFC=/data-store1/leesangjun/SSD/huggingface
IMAGE=actquant:tf5-gs15; IMAGE_TAR=/data-store1/leesangjun/images/actquant_tf5_261208.tar
J=$PROJ/experiments/$E/jobs.jsonl
s=$(date +%s); GPU=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)
echo "START $s $(hostname) GPU $GPU"
echo "{\"run_id\": \"$RID\", \"event\": \"started\", \"node\": \"$(hostname -s)\", \"gpu_type\": \"$GPU\", \"slurm\": \"${SLURM_JOB_ID}\"}" >> $J
DEV=$(nvidia-smi -L | cut -d '(' -f 2 | awk '{print $2}' | tr -d ')' | paste -s -d, -)
NAME=leesangjun_aqrl_${SLURM_JOB_ID}
trap 'docker rm -f $NAME > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT
docker image inspect $IMAGE > /dev/null 2>&1 || docker load -i $IMAGE_TAR
CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
docker run --rm --name $NAME --gpus "\"device=$DEV\"" --cpuset-cpus $CPUS --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun \
  -e PYTHONDONTWRITEBYTECODE=1 -v $ASSETS:/SSD/actquant_rloop -v $HFC:/SSD/huggingface:ro -v $PROJ:/SSD/actquant_rloop/work/rloop \
  --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/$E && source code/${ENVF:-env.sh} && export TRITON_CACHE_DIR=/tmp/triton VLLM_CACHE_ROOT=/tmp/vllm_cache && $(echo $CMD64 | base64 -d)" &
wait $!; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"slurm\": \"${SLURM_JOB_ID}\"}" >> $J
exit $rc
