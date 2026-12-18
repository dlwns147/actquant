#!/bin/bash
# usage (env P158_X, P158_CELLS exported by the caller): launch158.sh <gpu> <logname> <p158f.sh args...>  (container; GPU < 100 MiB checked twice 30 s apart; detached; START/EXIT stamps + jobs.jsonl in /SSD/actquant_rloop/E-0158)
R=/SSD/actquant_rloop/E-0158; cd $R; G=$1; LN=$2; shift 2
for k in 1 2; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ "$u" -lt 100 ] || { echo "gpu$G busy $u"; exit 1; }; [ $k = 1 ] && sleep 30; done
echo "{\"run_id\": \"E-0158-p1-$LN\", \"event\": \"start\", \"t\": $(date +%s), \"gpu\": $G}" >> $R/jobs.jsonl
CUDA_VISIBLE_DEVICES=$G setsid nohup bash -c "echo START \$(date +%s); bash $R/code/p158f.sh $*; rc=\$?; echo EXIT \$rc \$(date +%s); echo \"{\\\"run_id\\\": \\\"E-0158-p1-$LN\\\", \\\"event\\\": \\\"end\\\", \\\"rc\\\": \$rc, \\\"t\\\": \$(date +%s)}\" >> $R/jobs.jsonl" > $R/logs/$LN.log 2>&1 < /dev/null &
echo "launched $LN gpu$G"
