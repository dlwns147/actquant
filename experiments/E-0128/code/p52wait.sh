#!/bin/bash
# E-0128 p52 (aqrl_main): wait until GPU <g> has < 100 MiB (twice, 25 s apart), then p52calib.sh <g>. usage: p52wait.sh <g>
G=$1; busy() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -ge 100 ]; }
while :; do busy || { sleep 25; busy || break; }; sleep 60; done
s=$(date +%s); echo "{\"run_id\": \"E-0128-p52calib\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> /SSD/actquant_rloop/E-0128/jobs_gs15.jsonl
bash /SSD/actquant_rloop/E-0128/code/p52calib.sh $G; rc=$?
echo "{\"run_id\": \"E-0128-p52calib\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> /SSD/actquant_rloop/E-0128/jobs_gs15.jsonl
