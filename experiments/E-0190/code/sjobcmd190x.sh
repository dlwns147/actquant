#!/bin/bash
# sjobcmd190.sh NAME "CMD": run CMD (cwd /SSD/actquant_rloop/E-0190, env187.sh of E-0187 sourced) in the tf5 container on ONE Slurm GPU; blocks until it ends
# (sbatch --wait, for lab.py run). PART=RTXPro6000 (default: the GPU type of the E-0187 M0 replay) | L40S. Outputs go to the cluster
# asset tree (/SSD/actquant_rloop/E-0190 = /data-store1/.../E-0190; 175 T free; gs14 /SSD has only ~70 G free, too little for the records).
# Slurm log on the node, copied to experiments/E-0190/runs/NAME.slurm.log at exit (admin 12-21).
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0190; NAME=$1; CMD=$2; RID=E-0190-slurm-$NAME; LOG=$X/runs/$NAME.slurm.log; mkdir -p $X/runs
unset TMPDIR
PART=${PART:-RTXPro6000}; PQ=(-p $PART -q normal ${EXCL:+--exclude=$EXCL})
RID=$RID CMD="$CMD" PLANF=/SSD/actquant_rloop/E-0183/plans/HX1017.pt sbatch --parsable --wait --export=ALL,FINAL_LOG=$LOG "${PQ[@]}" -J aqrl_$RID \
  -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out $X/code/slurm190cmd.sbatch
