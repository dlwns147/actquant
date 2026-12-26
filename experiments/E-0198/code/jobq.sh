#!/bin/bash
# jobq.sh NAME HOURS SPEC..  one 1-GPU Slurm job through kjob: run140h.sh in the lead's container setting (= E-0194 slurm194cmd.sbatch); PARTS, QOS, EXCL from the environment
case "${PARTS:-}" in *B200*|*A100*) echo "no kernel image / no fp8 there"; exit 2;; esac
n=$1 h=$2; shift 2; P=/login2-data/leesangjun/SJ/actquant/rloop; source $P/experiments/E-0098/code/env_cluster.sh; A=/SSD/actquant_rloop
kjob -J aqrl_e198_$n -p ${PARTS:-L40S,RTX6000ADA} -q ${QOS:-normal} --gres=gpu:1 --cpus-per-task=${CPUS:-4} --mem=${MEM:-80G} --time=$h --exclude=${EXCL:-n83,n87,n90,n94,n95,n96} --image $IMAGE=$IMAGE_TAR \
 --mount $ASSETS:$A --mount $HFC:/SSD/huggingface:ro --mount $M4B_HOST:$A/models/Qwen/Qwen3.5-4B:ro --mount $PROJ:$A/work/rloop --mount $TF5_HOST:$A/work/search_tf5 --mount $ASSETS/E-0067/results:$A/work/rloop/experiments/E-0067/results:ro \
 -- bash -c "cd $A/work/rloop/experiments/E-0098 && source code/env.sh && cd $A/E-0191 && source $A/E-0187/code/env187.sh && export TRITON_CACHE_DIR=/tmp/triton_h && bash $A/work/rloop/experiments/${RUNSH:-E-0198/code/run140h.sh} $*"
