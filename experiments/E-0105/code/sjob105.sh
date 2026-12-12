#!/bin/bash
# sjob.sh <run_id> <pool: hp | rtx | cpu> "<cmd>" [extra sbatch args]: one Slurm job (1 GPU, or none for cpu); launch line first, then the submitted line with the job id. E-0105 copy of E-0100 sjob.sh (X, exp, sbatch file changed).
# hp = A100-80GB,H200,H200-ZT,H200-PCIe-ZT,B200-ZT (add_hpgpu); rtx = RTXPro6000 (normal; the GPU type of the gs15 A rows and S smoke).
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0105; J=$X/jobs.jsonl; RID=$1; POOL=$2; CMD=$3; shift 3
case $POOL in cpu) P=cpu-max10,cpu-max24; Q=nogpu; set -- --gres=none --mem=32G "$@";; hp) P=A100-80GB,H200,H200-ZT,H200-PCIe-ZT,B200-ZT; Q=add_hpgpu;; rtx) P=RTXPro6000; Q=normal;; *) echo "pool hp|rtx|cpu"; exit 1;; esac
LOG=$X/results/logs/$RID.log; mkdir -p $X/results/logs; [ ! -e $LOG ] || { echo "$LOG exists: use a new run_id"; exit 1; }
REV=$(cd $X && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0105",event="launch",launched=a[2],where="slurm",host=a[3],gpus=0 if a[4].startswith("cpu") else 1,gpu_ids="slurm",gpu_type=a[4],log=a[5],cmd=a[6],code_rev=a[7],status="running")))' "$RID" "$(date -Is)" "$(hostname -s)" "$P" "$LOG" "$CMD" "$REV" >> $J
unset TMPDIR
ID=$(RID=$RID CMD64=$(printf '%s' "$CMD" | base64 -w0) sbatch --parsable --export=ALL -p $P -q $Q -J aqrl_$RID -o $LOG "$@" $X/code/slurm105.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"job_id\": \"$ID\", \"host\": \"$(hostname -s)\"}" >> $J
echo "$RID $ID $(squeue -h -j $ID -o %T,%r)"
