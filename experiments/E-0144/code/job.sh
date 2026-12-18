#!/bin/bash
# job.sh <run_id> <log> <cmd...>: rule-7 wrapper (stamps + end line in experiments/E-0144/jobs.jsonl)
R=$1; L=$2; shift 2; J=/SSD/actquant_rloop/work/rloop/experiments/E-0144/jobs.jsonl
{ s=$(date +%s); echo "START $s $(hostname)"; "$@"; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"$R\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $J; } > $L 2>&1
