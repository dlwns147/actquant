#!/bin/bash
# sjob127.sh <run_id> <eta_min> "<cmd>" [extra sbatch args]: one Slurm H200 job (tools/slurm/vllm_job.sbatch, E-0127). Launch line with eta, then submitted line with the job id -> experiments/E-0127/jobs.jsonl.
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0127; J=$X/jobs.jsonl; RID=$1; ETA=$2; CMD=$3; shift 3
bash $X/code/sync127.sh
python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0127",event="launch",launched=a[2],where="slurm",pool="-p H200,H200-ZT -q add_hpgpu",eta_min=int(a[3]),cmd=a[4])))' "$RID" "$(date -Is)" "$ETA" "$CMD" >> $J
unset TMPDIR
ID=$(cd /login2-data/leesangjun/SJ/actquant/rloop && sbatch --parsable -p H200,H200-ZT -q add_hpgpu -t 2:00:00 -J aqrl_E-0127_$RID --export=ALL,E=E-0127,RID=$RID,ENVF=env127v.sh,CMD64=$(printf '%s' "$CMD" | base64 -w0) "$@" tools/slurm/vllm_job.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"job_id\": \"$ID\"}" >> $J
echo "$RID $ID $(squeue -h -j $ID -o %T,%r)"
