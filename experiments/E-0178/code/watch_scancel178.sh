#!/bin/bash
# login-node watcher: when the gs15 chain logs the start of capture, scancel the two own pending Slurm jobs (exact ids), record it, exit. Gives up after 14 h.
J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0178/jobs.jsonl
for i in $(seq 1 840); do
  if ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 'docker exec aqrl_main grep -q "start E-0178-p4-cap-t0" /SSD/actquant_rloop/E-0178/logs/chain178.log' 2>/dev/null; then
    scancel 1847709 1847741; echo "{\"run_id\": \"E-0178-p3-cap-t0\", \"event\": \"end\", \"status\": \"cancelled\", \"note\": \"scancel 1847709 and 1847741 at $(date -Is): gs15 chain E-0178-p4-chain started\"}" >> $J; exit 0
  fi; sleep 60
done
