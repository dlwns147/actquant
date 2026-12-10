#!/bin/bash
# wait (<= 4 h, on the log, never on a pid) for E-0079-A to end, then split B and the analysis
for i in $(seq 480); do
  if grep -q '^EXIT' results/logs/E-0079-A.log; then
    grep -q '^EXIT 0 ' results/logs/E-0079-A.log || { echo "A failed"; exit 1; }
    python code/main.py B && exec python code/analysis.py; exit 1
  fi; sleep 30
done; echo "A did not end in 4 h"; exit 1
