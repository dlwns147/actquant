#!/bin/bash
# q9_sjob.sh NAME "CMD": = sjobcmd194.sh with q9_slurm.sbatch (blocks until the job ends). Slurm log -> experiments/E-0194/runs/NAME.slurm.log
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194; NAME=$1; CMD=$2; RID=E-0194-slurm-$NAME; LOG=$X/runs/$NAME.slurm.log; mkdir -p $X/runs
unset TMPDIR
PART=${PART:-RTXPro6000}; PQ=(-p $PART -q normal ${EXCL:+--exclude=$EXCL})
RID=$RID CMD="$CMD" sbatch --parsable --wait --export=ALL,FINAL_LOG=$LOG "${PQ[@]}" -J aqrl_$RID \
  -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out $X/code/q9_slurm.sbatch
