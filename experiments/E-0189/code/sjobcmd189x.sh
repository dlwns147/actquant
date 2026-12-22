#!/bin/bash
# sjobcmd189x.sh = sjobcmd189.sh + --exclude=$EXCL: NAME "CMD": run CMD (cwd /SSD/actquant_rloop/E-0187, env187.sh sourced) in the tf5 container on ONE Slurm GPU; blocks until it ends
# (sbatch --wait, for lab.py run). PART=L40S (default: the stage-1 GPU type, needed for the validation set) | RTXPro6000. Outputs go to the cluster
# asset tree (/SSD/actquant_rloop/E-0187 = /data-store1/.../E-0187; 175 T free; gs14 /SSD has only ~70 G free, too little for the records).
# Slurm log on the node, copied to experiments/E-0187/runs/NAME.slurm.log at exit (admin 12-21).
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0189; NAME=$1; CMD=$2; RID=E-0189-slurm-$NAME; LOG=$X/runs/$NAME.slurm.log; mkdir -p $X/runs
unset TMPDIR
PART=${PART:-L40S}; PQ=(-p $PART -q normal --exclude=${EXCL:?})
RID=$RID CMD="$CMD" PLANF=/SSD/actquant_rloop/E-0183/plans/HX1017.pt sbatch --parsable --wait --export=ALL,FINAL_LOG=$LOG "${PQ[@]}" -J aqrl_$RID \
  -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out $X/code/slurm189cmd.sbatch
