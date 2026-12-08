#!/bin/bash
# E-0044 full run submission (login node: sbatch only). 10 generation shards (one per allocation) -> CPU panel selection
# (afterok all shards) -> 10 restore-panel jobs (afterok selection) -> CPU finalize (afterok all panels).
# Every job: START / EXIT stamps, its end line appended to jobs.jsonl, exit with the workload's code.
set -e
P=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0044
JL=$P/jobs.jsonl
C=/NAS/SJ/actquant/rloop/experiments/E-0044
R=$C/results
CJ=/home1/leesangjun/sbatch/actquant/cpu_job.sh
PIP="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
REV=$(cd $P && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
GPU="-p L40S -q normal --exclude=n85 --gres=gpu:1 --cpus-per-task=4 --mem=64G"
CPU="-p cpu-max16,cpu-max10,cpu-max24 -q nogpu -c 4 --mem=32G"

submit() {   # submit <run_id> <gpus> <dependency or ''> <sbatch resources> <container command>
  local RID=$1 G=$2 DEP=$3 RES=$4 CMD=$5
  local LOG=$P/results/logs/$RID.log
  local TYPE=$([ "$G" = 0 ] && echo cpu || echo L40S)
  python3 -c "import json,sys,datetime; print(json.dumps(dict(run_id=sys.argv[1], exp='E-0044', event='launch', launched=datetime.datetime.now().isoformat(timespec='seconds'), where='slurm', gpus=int(sys.argv[2]), gpu_ids='', gpu_type=sys.argv[3], log='experiments/E-0044/results/logs/'+sys.argv[1]+'.log', cmd=sys.argv[4], code_rev=sys.argv[5], depends=sys.argv[6], status='running')))" "$RID" "$G" "$TYPE" "$CMD" "$REV" "$DEP" >> $JL
  local D=""
  [ -n "$DEP" ] && D="--dependency=afterok:$DEP"
  local J
  J=$(sbatch --parsable $RES $D -J aqrl_$RID -o $LOG --wrap "bash -c 's=\$(date +%s); echo START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES; bash $CJ \"$CMD\"; rc=\$?; e=\$(date +%s); echo EXIT \$rc \$e; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $JL; exit \$rc'")
  echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"job_id\": \"$J\", \"where\": \"slurm:$J\"}" >> $JL
  echo $J
}

mkdir -p $P/results/raw/gen $P/results/raw/panel $P/results/logs
GEN=()
for a in 0 1 2 3 4 5 6 7 8 9; do
  GEN+=($(submit E-0044-gen-a$a 1 "" "$GPU" "$PIP && python3 -u $C/code/gen.py --alloc $a --out $R/raw/gen"))
done
SEL=$(submit E-0044-select 0 "$(IFS=:; echo "${GEN[*]}")" "$CPU" "python3 -u $C/code/select_panel.py --gen $R/raw/gen --out $R/raw/panel")
PAN=()
for a in 0 1 2 3 4 5 6 7 8 9; do
  PAN+=($(submit E-0044-panel-a$a 1 "$SEL" "$GPU" "$PIP && python3 -u $C/code/panel.py --alloc $a --gen $R/raw/gen --panel $R/raw/panel/panel.json --heads $R/heads/heads.json --out $R/raw/panel"))
done
FIN=$(submit E-0044-finalize 0 "$(IFS=:; echo "${PAN[*]}")" "$CPU" "bash $C/code/finalize.sh")
echo "gen ${GEN[*]} select $SEL panel ${PAN[*]} finalize $FIN"
