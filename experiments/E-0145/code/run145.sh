#!/bin/bash
# usage: run145.sh <gpu> <seed> <win a:b> <ns> <rep> ; refuses a GPU with >= 300 MiB used; logs a rule-7 line to experiments/E-0145/jobs.jsonl
G=$1; S=$2; W=$3; NS=$4; R=$5; X=/SSD/actquant_rloop/E-0145; C=/SSD/actquant_rloop/work/rloop/experiments/E-0145; N=s${S}_w${W/:/-}_r$R
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 300 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
export CUDA_VISIBLE_DEVICES=$G; source $C/code/env145.sh
s=$(date +%s)
python -u $C/code/native145.py --model $M4B --seed $S --win $W --ns $NS --rep $R --out $X/out/$N.pt > $X/logs/$N.log 2>&1; rc=$?
e=$(date +%s); echo "{\"run_id\": \"E-0145-$N\", \"gpu\": $G, \"rc\": $rc, \"start\": $s, \"end\": $e, \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\"}" >> $C/jobs.jsonl
rm -rf /tmp/triton145_$G; exit $rc
