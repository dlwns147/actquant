#!/bin/bash
# E-0045 phase 1: build actquant:tf5-261207 from code/Dockerfile on a Slurm GPU node (docker on the node, like
# sbatch/subset/img831.sh and sbatch/actquant/build_pro_image.sh), save it to /data-store1/leesangjun/images/actquant_tf5_261207.tar.
# Usage (inside the sbatch --wrap with START / EXIT stamps): bash build_tf5.sh
set -u
TAG=actquant:tf5-261207; OUT=/data-store1/leesangjun/images/actquant_tf5_261207.tar
E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045; SRC=/login2-data/leesangjun/SJ/actquant/search_tf5/quant/kivi_utils
CTX=/tmp/aqrl_tf5_ctx_${SLURM_JOB_ID:-x}_${RANDOM}
trap 'rm -rf ${CTX}' 0
echo "node $(hostname) job ${SLURM_JOB_ID:-x} $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
mkdir -p ${CTX}/kivi_src && cp ${E}/code/Dockerfile ${CTX}/ && cp ${SRC}/setup.py ${CTX}/kivi_src/ && cp -r ${SRC}/csrc ${CTX}/kivi_src/ || exit 2
t0=$(date +%s)
docker build --network host --progress=plain -t ${TAG} ${CTX} || { echo "BUILD FAILED"; exit 1; }
echo "build done $(( $(date +%s) - t0 )) s"
docker run --rm ${TAG} cat /opt/pip_freeze_tf5.txt > ${E}/results/pip_freeze_tf5.txt
docker run --rm ${TAG} cat /opt/kivi_build.log > ${E}/results/kivi_build.log
docker image inspect ${TAG} --format '{{.Id}} {{.Size}}'
docker save -o ${OUT} ${TAG} || { echo "SAVE FAILED"; exit 3; }
ls -la ${OUT}; echo "saved $(( $(date +%s) - t0 )) s"
