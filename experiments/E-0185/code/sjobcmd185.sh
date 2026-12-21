#!/bin/bash
# sjobcmd185.sh NAME "CMD": run CMD in the E-0185 container env on one Slurm GPU (blocks until done when WAIT=1)
# PART=RTXPro6000 (QOS normal, default) or another partition (H200; A100 fails: no fp8e4nv) with QOS add_hpgpu, exclude n65,n84,n49,n80,n60
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0185; NAME=$1; CMD=$2; RID=E-0185-slurm-$NAME; LOG=$X/runs/$NAME.slurm.log; mkdir -p $X/runs
unset TMPDIR
W=""; [ "${WAIT:-0}" = 1 ] && W="--wait"
PART=${PART:-RTXPro6000}; if [ "$PART" != RTXPro6000 ] && [ "$PART" != L40S ]; then PQ=(-p $PART -q add_hpgpu --exclude=n65,n84,n49,n80,n60); else PQ=(-p $PART -q normal); fi
ID=$(RID=$RID CMD="$CMD" PLANF=/SSD/actquant_rloop/E-0183/plans/${PLAN:-HX1017}.pt sbatch --parsable $W --export=ALL,FINAL_LOG=$LOG "${PQ[@]}" -J aqrl_$RID -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out $X/code/slurm185cmd.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"where\": \"slurm $PART\", \"gpu\": 1, \"cmd\": \"$CMD job $ID\", \"at\": \"$(date -Iseconds)\"}" >> $X/jobs.jsonl
echo "$RID $ID"
