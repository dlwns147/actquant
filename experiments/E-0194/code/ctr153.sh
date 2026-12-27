#!/bin/bash
# ctr153.sh CMD: ctr147.sh + the parked recordings (targets of the links in E-0187/out/rec) mounted read-only
source /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098/code/env_cluster.sh
docker image inspect $IMAGE > /dev/null 2>&1 || { echo "no image on $(hostname)"; exit 9; }
exec docker run --rm --name leesangjun_e153_$SLURM_JOB_ID --cpus ${SLURM_CPUS_PER_TASK:-4} --memory 15g --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src $MOUNTS -v /login2-data/leesangjun/SJ/actquant_rloop_parked:/login2-data/leesangjun/SJ/actquant_rloop_parked:ro --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code && $1"
