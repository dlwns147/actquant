#!/bin/bash
# launch_arm.sh <pickkey> <gpu> [smoke]: one detached job (job.sh: refuses a busy GPU, jobs.jsonl lines, START / EXIT stamps). Run from anywhere. Full job id E-0097-Tc-<pickkey>; smoke id E-0097-Tc-<pickkey>-smoke.
# Never launch two jobs on one GPU. Cap 64 GPU-h is the experiment cap (about 5 GPU-h per 200 items per arm).
K=$1; G=$2; M=${3:-full}; [ -n "$K" ] && [ -n "$G" ] || { echo "usage: launch_arm.sh <pickkey> <gpu> [smoke]"; exit 2; }
[ "$K" = 1_uniform ] && { echo "arm 1 = uniform KV2 = the kv2 arm (exec_6 rows), nothing to launch"; exit 0; }
X=/SSD/actquant_rloop/work/rloop/experiments/E-0097
if [ "$M" = smoke ]; then RID=E-0097-Tc-$K-smoke; CMD="bash \$E97/code/arm_chain.sh $K smoke"; else RID=E-0097-Tc-$K; CMD="bash \$E97/code/arm_chain.sh $K"; fi
exec bash $X/code/job.sh $RID $G "$CMD"
