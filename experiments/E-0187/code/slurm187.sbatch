#!/bin/bash
# One E-0187 stage-2 gen187 job (env TAG = spec name, ARM = HX|Q9, RID) on a Slurm RTXPro6000 GPU in the tf5 image (= E-0185 slurm185.sbatch: Slurm log on
# the node's /local-data, copied to the login disk once at exit (admin 12-21); outputs go to the cluster asset tree /SSD/actquant_rloop/E-0187/out/s2).
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098; J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187/jobs.jsonl
source $X/code/env_cluster.sh
s=$(date +%s); echo "START $s $(hostname)"
GPUFLAG=(--gpus "\"device=$(nvidia-smi -L | cut -d '(' -f 2 | awk '{print $2}' | tr -d ')' | paste -s -d, -)\""); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "{\"run_id\": \"$RID\", \"event\": \"started\", \"where\": \"slurm $(hostname -s)\", \"gpu\": \"$GPU\", \"at\": \"$(date -Iseconds)\"}" >> $J
NAME=leesangjun_aqrl_${SLURM_JOB_ID}
copy_log() { docker rm -f $NAME > /dev/null 2>&1; L=/local-data/user-data/$USER/job_${SLURM_JOB_ID}/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out; [ -n "${FINAL_LOG:-}" ] && [ -f "$L" ] && cp "$L" "$FINAL_LOG"; }
trap copy_log EXIT
trap 'exit 143' TERM INT
docker image inspect $IMAGE > /dev/null 2>&1 || docker load -i $IMAGE_TAR
CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
docker run --rm --name $NAME "${GPUFLAG[@]}" --cpuset-cpus $CPUS --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -e USER=leesangjun -e PYTHONDONTWRITEBYTECODE=1 -e SLURM_JOB_ID=$SLURM_JOB_ID \
  $MOUNTS --entrypoint bash $IMAGE -c "cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && bash code/run187s2.sh $TAG $ARM 0" &
wait $!; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"done\", \"where\": \"slurm $(hostname -s)\", \"gpu\": \"$GPU\", \"rc\": $rc, \"wall_s\": $((e-s)), \"at\": \"$(date -Iseconds)\"}" >> $J
exit $rc
