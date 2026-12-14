#!/bin/bash
# E-0126 p4 helper (login nohup): waits for the gs15 run ids given ($@) to end, pulls gs15 results, appends the p4 tok/s table to report.md, end line.
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126; SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; t0=$(date +%s)
for rid in "$@"; do until $SSH "grep -q EXIT /SSD/actquant_rloop/E-0126/logs/$rid.log" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 36000 ] && break 2; sleep 60; done; done
bash $X/code/x126.sh pull > /dev/null 2>&1
{ echo; echo "### helper 집계 p4 (자동, $(date '+%m-%d %H:%M'); 표만)"; python3 $X/code/sum126.py $X/results/gs15/p4 | sed -n 1,40p; } >> $X/report.md
echo "{\"run_id\": \"E-0126-p4-helper\", \"event\": \"end\", \"status\": \"done\", \"end\": $(date +%s), \"note\": \"p4 table appended to report.md\"}" >> $X/jobs.jsonl
