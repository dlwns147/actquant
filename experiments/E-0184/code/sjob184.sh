#!/bin/bash
# sjob184.sh TAG MFX [BR]: submit one br184* spec (cluster copy /data-store1/.../E-0184/specs/TAG.json) to RTXPro6000; outputs in /data-store1/.../E-0184/out
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0184; TAG=$1; MFX=$2; BR=${3:-br184}; RID=E-0184-slurm-$TAG; LOG=$X/runs/$TAG.slurm.log; mkdir -p $X/runs
unset TMPDIR
ID=$(RID=$RID TAG=$TAG MFX=$MFX BR=$BR sbatch --parsable --export=ALL -p RTXPro6000 -q normal -J aqrl_$RID -o $LOG $X/code/slurm184.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"where\": \"slurm RTXPro6000\", \"gpu\": 1, \"cmd\": \"$BR $TAG MF $MFX job $ID\", \"at\": \"$(date -Iseconds)\"}" >> $X/jobs.jsonl
echo "$RID $ID"
