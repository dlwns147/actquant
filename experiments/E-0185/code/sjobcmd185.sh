#!/bin/bash
# sjobcmd185.sh NAME "CMD": run CMD in the E-0185 container env on one Slurm RTXPro6000 GPU (blocks until done when WAIT=1)
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0185; NAME=$1; CMD=$2; RID=E-0185-slurm-$NAME; LOG=$X/runs/$NAME.slurm.log; mkdir -p $X/runs
unset TMPDIR
W=""; [ "${WAIT:-0}" = 1 ] && W="--wait"
ID=$(RID=$RID CMD="$CMD" PLANF=/SSD/actquant_rloop/E-0183/plans/${PLAN:-HX1017}.pt sbatch --parsable $W --export=ALL -p RTXPro6000 -q normal -J aqrl_$RID -o $LOG $X/code/slurm185cmd.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"where\": \"slurm RTXPro6000\", \"gpu\": 1, \"cmd\": \"$CMD job $ID\", \"at\": \"$(date -Iseconds)\"}" >> $X/jobs.jsonl
echo "$RID $ID"
