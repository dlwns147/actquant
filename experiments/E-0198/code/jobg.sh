#!/bin/bash
# job.sh NAME HOURS JOB..   one 1-GPU Slurm job through kjob (run under lab.py run)
case "${PARTS:-}" in *B200*) echo "B200: our kernels have no image for it (r8, 12-26)"; exit 2;; esac
n=$1 h=$2; shift 2; P=/login2-data/leesangjun/SJ/actquant/rloop; source $P/experiments/E-0098/code/env_cluster.sh
kjob -J aqrl_e198_$n -p ${PARTS:-L40S,RTX6000ADA} -q ${QOS:-normal} --gres=gpu:1 --cpus-per-task=${CPUS:-4} --mem=${MEM:-80G} --time=$h --exclude=n83,n87,n90,n94,n95,n96 --image $IMAGE=$IMAGE_TAR \
 --mount $ASSETS:/SSD/actquant_rloop --mount $HFC:/SSD/huggingface:ro --mount $M4B_HOST:/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B:ro --mount $PROJ:/SSD/actquant_rloop/work/rloop --mount $TF5_HOST:/SSD/actquant_rloop/work/search_tf5 --mount $ASSETS/E-0067/results:/SSD/actquant_rloop/work/rloop/experiments/E-0067/results:ro \
 -- bash /SSD/actquant_rloop/work/rloop/experiments/E-0198/code/run198g.sh "$@"
