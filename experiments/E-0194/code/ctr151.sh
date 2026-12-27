#!/bin/bash
# ctr147.sh CMD: CMD in the tf5 image on a CPU node, mounts of slurm194cmd.sbatch, no GPU (inside cpu_job.sh)
source /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098/code/env_cluster.sh
docker image inspect $IMAGE > /dev/null 2>&1 || { echo "no image on $(hostname)"; exit 9; }
exec docker run --rm --name leesangjun_e151_$SLURM_JOB_ID --cpus ${SLURM_CPUS_PER_TASK:-4} --memory 15g --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src $MOUNTS --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code && $1"
