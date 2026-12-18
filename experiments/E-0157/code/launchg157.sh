#!/bin/bash
# usage: launchg157.sh <gpu> <logname> <script> [args]  (container; GPU < 100 MiB twice 30 s apart; detached; jobs.jsonl start/end)
R=/SSD/actquant_rloop/E-0157; cd $R; G=$1; LN=$2; SC=$3; shift 3
for k in 1 2; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ "$u" -lt 100 ] || { echo "gpu$G busy $u"; exit 1; }; [ $k = 1 ] && sleep 30; done
echo "{\"run_id\": \"E-0157-p1-$LN\", \"event\": \"start\", \"t\": $(date +%s), \"gpu\": $G}" >> $R/jobs.jsonl
setsid nohup bash -c "bash $R/code/$SC $G $*; rc=\$?; echo EXIT \$rc \$(date +%s); echo \"{\\\"run_id\\\": \\\"E-0157-p1-$LN\\\", \\\"event\\\": \\\"end\\\", \\\"rc\\\": \$rc, \\\"t\\\": \$(date +%s)}\" >> $R/jobs.jsonl" > $R/logs/$LN.log 2>&1 < /dev/null &
echo "launched $LN gpu$G"
