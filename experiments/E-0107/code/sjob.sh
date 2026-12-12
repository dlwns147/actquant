#!/bin/bash
# sjob.sh <run_id> <pool: rtx | hp | cpu | sandbox> "<cmd>" [extra sbatch args]: one E-0107 Slurm job; jobs.jsonl launch + submitted lines (E-0099 / E-0100 recipe).
# rtx = RTXPro6000 (all arms of a cell on this type); cpu = CPU job in the tf5 image WITH network (item builders); sandbox = no network, code / data
# read-only, results/lcb writable (LiveCodeBench program execution, lcb99.py).
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0107; J=$X/jobs.jsonl; RID=$1; POOL=$2; CMD=$3; shift 3
case $POOL in cpu|sandbox) P=cpu-max10,cpu-max24; Q=nogpu; set -- --gres=none --mem=48G "$@";; hp) P=A100-80GB,H200; Q=add_hpgpu;; rtx) P=RTXPro6000; Q=normal;; h200) P=H200; Q=add_hpgpu;; h200zt) P=H200-ZT; Q=zt;; *) echo pool; exit 1;; esac
LOG=$X/results/logs/$RID.log; mkdir -p $X/results/logs; [ ! -e $LOG ] || { echo "$LOG exists: use a new run_id"; exit 1; }
REV=$(cd $X && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -I -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0107",event="launch",launched=a[2],where="slurm",host=a[3],gpus=0 if a[4].startswith("cpu") else 1,gpu_ids="slurm",gpu_type=a[4],log=a[5],cmd=a[6],code_rev=a[7],status="running")))' "$RID" "$(date -Is)" "$(hostname -s)" "$P" "$LOG" "$CMD" "$REV" >> $J
unset TMPDIR
ID=$(POOL=$POOL RID=$RID CMD64=$(printf '%s' "$CMD" | base64 -w0) sbatch --parsable --export=ALL -p $P -q $Q -J aqrl_$RID -o $LOG "$@" $X/code/slurm107.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"job_id\": \"$ID\", \"host\": \"$(hostname -s)\"}" >> $J
echo "$RID $ID $(squeue -h -j $ID -o %T,%r)"
