#!/bin/bash
# sjob185.sh TAG MFX [BRARGS] (env SPECN = spec name if not TAG, PLAN = HX1017|B2T, WAIT=1 blocks until the job ends, for lab.py run): submit one br185 spec (cluster copy /data-store1/.../E-0185/specs/TAG.json) to RTXPro6000; outputs in /data-store1/.../E-0185/out
set -eu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0185; TAG=$1; MFX=$2; BRARGS=${3:-}; RID=E-0185-slurm-$TAG; LOG=$X/runs/$TAG.slurm.log; mkdir -p $X/runs
unset TMPDIR
W=""; [ "${WAIT:-0}" = 1 ] && W="--wait"
ID=$(RID=$RID TAG=$TAG SPECN=${SPECN:-$TAG} PLANF=/SSD/actquant_rloop/E-0183/plans/${PLAN:-HX1017}.pt MFX=$MFX BRARGS="$BRARGS" sbatch --parsable $W -p RTXPro6000 -q normal -J aqrl_$RID -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out --export=ALL,FINAL_LOG=$LOG $X/code/slurm185.sbatch)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"where\": \"slurm RTXPro6000\", \"gpu\": 1, \"cmd\": \"br185 $TAG MF $MFX $BRARGS job $ID\", \"at\": \"$(date -Iseconds)\"}" >> $X/jobs.jsonl
echo "$RID $ID"
