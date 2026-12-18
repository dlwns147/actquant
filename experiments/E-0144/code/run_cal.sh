#!/bin/bash
# usage: run_cal.sh <gpu> <arm> <seed> [n]   -> /SSD/actquant_rloop/E-0144/cal/<arm>_s<seed>.pt ; refuses a GPU with >= 300 MiB used
G=$1; ARM=$2; S=$3; N=${4:-32}; X=/SSD/actquant_rloop/E-0144; C=/SSD/actquant_rloop/work/rloop/experiments/E-0144/code
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 300 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
export CUDA_VISIBLE_DEVICES=$G; source $C/env144.sh; T=${ARM}_s$S; [ $N = 32 ] || T=smoke_$T
s=$(date +%s)
python -u $C/calib144.py --model $M4B --arm $ARM --seed $S --n $N --out $X/cal/$T.pt > $X/logs/$T.log 2>&1; rc=$?
e=$(date +%s); echo "{\"run\": \"$T\", \"gpu\": $G, \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $X/jobs.jsonl
rm -rf /tmp/triton144_$G; exit $rc
