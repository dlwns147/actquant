#!/bin/bash
# sjob187.sh TAG ARM : submit one stage-2 gen187 job (cluster copy /data-store1/.../E-0187/specs/TAG.json, arm HX|Q9) to Slurm RTXPro6000 and BLOCK until it
# ends (sbatch --wait, for lab.py run); Slurm log on the node, copied to experiments/E-0187/runs/s2_ARM_TAG.slurm.log at exit.
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187; TAG=$1; ARM=$2; RID=E-0187-slurm-s2_${ARM}_$TAG; LOG=$X/runs/s2_${ARM}_$TAG.slurm.log; mkdir -p $X/runs
unset TMPDIR
RID=$RID TAG=$TAG ARM=$ARM sbatch --parsable --wait -p RTXPro6000 -q normal -J aqrl_$RID -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out --export=ALL,FINAL_LOG=$LOG $X/code/slurm187.sbatch
