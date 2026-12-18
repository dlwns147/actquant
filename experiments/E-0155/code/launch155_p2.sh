#!/bin/bash
# usage: launch155.sh <gpu> <logname> <p155f.sh args...>  (container; double free check 40 s apart; detached; START/EXIT stamps + jobs.jsonl)
R=/SSD/actquant_rloop/E-0155; cd $R; G=$1; LN=$2; shift 2
u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ "$u" -lt 100 ] || { echo "gpu$G busy $u"; exit 1; }
sleep 30; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ "$u" -lt 100 ] || { echo "gpu$G busy $u"; exit 1; }
echo "{\"run_id\": \"E-0155-p2-$LN\", \"event\": \"start\", \"t\": $(date +%s), \"gpu\": $G}" >> $R/jobs.jsonl
CUDA_VISIBLE_DEVICES=$G setsid nohup bash -c "echo START \$(date +%s); bash $R/code/p155f.sh $*; rc=\$?; echo EXIT \$rc \$(date +%s); echo \"{\\\"run_id\\\": \\\"E-0155-p2-$LN\\\", \\\"event\\\": \\\"end\\\", \\\"rc\\\": \$rc, \\\"t\\\": \$(date +%s)}\" >> $R/jobs.jsonl" > $R/logs/$LN.log 2>&1 < /dev/null &
echo "launched $LN gpu$G"
