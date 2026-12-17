#!/bin/bash
# usage: launch76.sh <gpu> <logname> <p76f.sh args...>   (double free check 40 s apart, detached)
cd /SSD/actquant_rloop/E-0128; G=$1; LN=$2; shift 2
u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ $u -lt 100 ] || { echo "gpu$G busy $u"; exit 1; }
sleep 40; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ $u -lt 100 ] || { echo "gpu$G busy $u"; exit 1; }
echo "{\"run_id\": \"E-0128-p76-$LN\", \"event\": \"started\", \"t\": $(date +%s), \"gpu\": $G}" >> jobs_gs15.jsonl
CUDA_VISIBLE_DEVICES=$G setsid nohup bash -c "bash code76/p76f.sh $*; echo \"{\\\"run_id\\\": \\\"E-0128-p76-$LN\\\", \\\"event\\\": \\\"end\\\", \\\"rc\\\": \$?, \\\"t\\\": \$(date +%s)}\" >> jobs_gs15.jsonl" > logs/p76_$LN.log 2>&1 < /dev/null &
echo "launched $LN gpu$G"
