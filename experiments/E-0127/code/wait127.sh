#!/bin/bash
# wait127.sh <run_id> [max_s=540]: returns when jobs.jsonl has an end line for the run_id (prints it) or after max_s
J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0127/jobs.jsonl; t=0
while [ $t -lt ${2:-540} ]; do
  l=$(grep "\"run_id\": \"$1\"" $J | grep '"event": "end"' | tail -1); [ -n "$l" ] && { echo "$l"; exit 0; }
  sleep 15; t=$((t+15))
done; echo "still running: $(squeue -h -n aqrl_E-0127_$1 -o '%T %M %R' 2>&1)"
