#!/bin/bash
# One E-0184 br184* job on a Slurm RTXPro6000 GPU in the tf5 image (copy of E-0178 slurm178.sbatch without the spawn logic). Env: RID, TAG (spec name), MFX, BR.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098; J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0184/jobs.jsonl
source $X/code/env_cluster.sh
s=$(date +%s); echo "START $s $(hostname)"
GPUFLAG=(--gpus "\"device=$(nvidia-smi -L | cut -d '(' -f 2 | awk '{print $2}' | tr -d ')' | paste -s -d, -)\""); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "{\"run_id\": \"$RID\", \"event\": \"started\", \"where\": \"slurm $(hostname -s)\", \"gpu\": \"$GPU\", \"at\": \"$(date -Iseconds)\"}" >> $J
NAME=leesangjun_aqrl_${SLURM_JOB_ID}
trap 'docker rm -f $NAME > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT
docker image inspect $IMAGE > /dev/null 2>&1 || docker load -i $IMAGE_TAR
CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
docker run --rm --name $NAME "${GPUFLAG[@]}" --cpuset-cpus $CPUS --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun -e PYTHONDONTWRITEBYTECODE=1 -e BR=${BR:-br184} -e ENVF=${ENVF:-env184.sh} -e E126_LS=${E126_LS:-1073741824} -e E184_QDEC=${E184_QDEC:-1} ${E168_PLAN:+-e E168_PLAN=$E168_PLAN} \
  $MOUNTS --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0184 && bash code/run184.sh $TAG 0 specs/$TAG.json $MFX" &
wait $!; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"done\", \"where\": \"slurm $(hostname -s)\", \"gpu\": \"$GPU\", \"rc\": $rc, \"wall_s\": $((e-s)), \"cmd\": \"$BR $TAG MF $MFX\", \"at\": \"$(date -Iseconds)\"}" >> $J
exit $rc
