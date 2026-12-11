#!/bin/bash
# sjob.sh <run_id> <pool: hp | zt | rtx | cpu | sandbox> "<cmd>" : one Slurm job; jobs.jsonl launch + submitted lines (E-0098 recipe).
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0099; J=$X/jobs.jsonl; RID=$1; POOL=$2; CMD=$3; shift 3
case $POOL in cpu|sandbox) P=cpu-max10,cpu-max24; Q=nogpu; set -- --gres=none --mem=32G "$@";; hp) P=A100-80GB,H200; Q=add_hpgpu;; zt) P=H200-ZT,H200-PCIe-ZT,B200-ZT; Q=zt;; rtx) P=RTXPro6000; Q=normal;; *) echo pool; exit 1;; esac
LOG=$X/results/logs/$RID.log; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
REV=$(cd $X && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -I -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0099",event="launch",launched=a[2],where="slurm",host=a[3],gpus=0 if a[4].startswith("cpu") else 1,gpu_ids="slurm",gpu_type=a[4],log=a[5],cmd=a[6],code_rev=a[7],status="running")))' "$RID" "$(date -Is)" "$(hostname -s)" "$P" "$LOG" "$CMD" "$REV" >> $J
unset TMPDIR
ID=$(POOL=$POOL RID=$RID CMD64=$(printf '%s' "$CMD" | base64 -w0) sbatch --parsable --export=ALL -p $P -q $Q -J aqrl_$RID -o $LOG "$@" $X/code/slurm99.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"job_id\": \"$ID\", \"host\": \"$(hostname -s)\"}" >> $J
echo "$RID $ID $(squeue -h -j $ID -o %T,%r)"
