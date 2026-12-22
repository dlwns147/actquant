#!/bin/bash
# CODE=<dir> sjob186c.sh TAG PART "<run186 args with /work paths>" (PART = L40S | RTXPro6000; WAIT=1 blocks, for lab.py run): copies E-0186/code and
# data/prompts to the /data-store1 work dir, submits slurm186c.sbatch. Outputs /data-store1/.../E-0186/{out,logs}.
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0186; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0186
TAG=$1; PART=$2; ARGS=$3; RID=E-0186-slurm-$TAG; mkdir -p $X/runs $A/${CODE:?} $A/data/prompts_e $A/out $A/logs
cp $X/code/*.py $A/$CODE/; cp $X/results/prompts_e/prompts.json $A/data/prompts_e/
unset TMPDIR; W=""; [ "${WAIT:-0}" = 1 ] && W="--wait"
ID=$(RID=$RID TAG=$TAG ARGS="$ARGS" sbatch --parsable $W -p $PART -q normal -J aqrl_$RID -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out --export=ALL,FINAL_LOG=$X/runs/$TAG.slurm.log $X/code/slurm186c.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"where\": \"slurm $PART\", \"gpu\": 1, \"cmd\": \"run186 $ARGS job $ID\", \"at\": \"$(date -Iseconds)\"}" >> $X/jobs.jsonl
echo "$RID $ID"
