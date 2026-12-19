#!/bin/bash
# sjob173.sh <run_id> "<cmd>" [extra sbatch args]: one RTXPro6000 Slurm job; launch line, then submitted line, in E-0173/jobs.jsonl
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0173; J=$X/jobs.jsonl; RID=$1; CMD=$2; shift 2
LOG=$X/results/logs/$RID.log; mkdir -p $X/results/logs; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
REV=$(cd $X && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],launched=a[2],where="slurm",gpus=1,gpu_ids="slurm",gpu_type="RTXPro6000",log=a[3],cmd=a[4],code_rev=a[5],status="running",host=a[6],eta=a[7])))' "$RID" "$(date -Is)" "$LOG" "$CMD" "$REV" "$(hostname -s)" "${ETA:-}" >> $J
unset TMPDIR
ID=$(RID=$RID CMD64=$(printf '%s' "$CMD" | base64 -w0) sbatch --parsable --export=ALL -p RTXPro6000 -q normal -J aqrl_$RID -o $LOG "$@" $X/code/slurm173.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"job_id\": \"$ID\"}" >> $J
echo "$RID $ID $(squeue -h -j $ID -o %T,%r)"
