#!/bin/bash
# sjob185.sh TAG MFX [BRARGS]: submit one br185 spec (cluster copy /data-store1/.../E-0185/specs/TAG.json) to RTXPro6000; outputs in /data-store1/.../E-0185/out
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0185; TAG=$1; MFX=$2; BRARGS=${3:-}; RID=E-0185-slurm-$TAG; LOG=$X/runs/$TAG.slurm.log; mkdir -p $X/runs
unset TMPDIR
ID=$(RID=$RID TAG=$TAG MFX=$MFX BRARGS="$BRARGS" sbatch --parsable --export=ALL -p RTXPro6000 -q normal -J aqrl_$RID -o $LOG $X/code/slurm185.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"where\": \"slurm RTXPro6000\", \"gpu\": 1, \"cmd\": \"br185 $TAG MF $MFX $BRARGS job $ID\", \"at\": \"$(date -Iseconds)\"}" >> $X/jobs.jsonl
echo "$RID $ID"
