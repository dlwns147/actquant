#!/bin/bash
# kjob_9b.sh NAME "CMD" = kjob194.sh with the 9B's tree (root9b.sh) mounted over the 4B's E-0191, E-0194, read basis and model folder, RTX PRO 6000 only. env PART QOS EXCL
set -eu
P=/login2-data/leesangjun/SJ/actquant/rloop; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop; H=/data-store1/leesangjun/SSD/huggingface; W=/SSD/actquant_rloop; R=$A/E-0194/q9root
[ -f $R/E-0194/q9/w4-awqclipstd-packed.safetensors ] || { echo "no packed weights: bash root9b.sh weights first"; exit 2; }
exec kjob -J aqrl_E-0194-slurm-9b_$1 -p ${PART:-RTXPro6000} -q ${QOS:-normal} ${EXCL:+--exclude=$EXCL} -N 1 -n 1 --gres=gpu:1 --cpus-per-task=8 --mem=96G \
  --image actquant:tf5-gs15=/data-store1/leesangjun/images/actquant_tf5_261208.tar --mount $A:$W --mount $H:/SSD/huggingface \
  --mount $R/E-0191:$W/E-0191 --mount $R/E-0194:$W/E-0194 --mount $R/E-0190/out/basis_all:$W/E-0190/out/basis_all --mount $R/E-0194/q9/q35_9b_w4awqclipstd_bf16:$W/models/q35_4b_w4awqclipstd_bf16 \
  --mount $P:$W/work/rloop --mount $A/E-0098/search_tf5:$W/work/search_tf5 --mount $A/E-0067/results:$W/work/rloop/experiments/E-0067/results \
  --env E168_PLAN=$W/E-0183/plans/HX1017.pt --env PYTHONDONTWRITEBYTECODE=1 \
  -- bash -c "cd $W/work/rloop/experiments/E-0098 && source code/env.sh && cd $W/E-0191 && source $W/E-0187/code/env187.sh && export TRITON_CACHE_DIR=/tmp/triton_\$SLURM_JOB_ID && $2"
