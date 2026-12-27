#!/bin/bash
# sjobcmd194q.sh (= sjobcmd194.sh + env QOS) NAME "CMD": = E-0190 sjobcmd190x.sh for E-0191 (cwd /SSD/actquant_rloop/E-0191, env187.sh sourced, one RTX PRO 6000; blocks until it ends). Slurm log -> experiments/E-0194/runs/NAME.slurm.log
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194; NAME=$1; CMD=$2; RID=E-0194-slurm-$NAME; LOG=$X/runs/$NAME.slurm.log; mkdir -p $X/runs
unset TMPDIR
PART=${PART:-RTXPro6000}; PQ=(-p $PART -q ${QOS:-normal} ${EXCL:+--exclude=$EXCL})
RID=$RID CMD="$CMD" PLANF=/SSD/actquant_rloop/E-0183/plans/HX1017.pt sbatch --parsable --wait --export=ALL,FINAL_LOG=$LOG "${PQ[@]}" -J aqrl_$RID \
  -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out $X/code/slurm194cmd.sbatch
