#!/bin/bash
# E-0121 p1c finisher helper (login node, light): one line per 120 s poll. Wait condition: the 6 p1c workers (logs_cc1..6) all printed "all cells finished"
# (counted with grep -c, no `set --` parsing). Then pull grid1c / jobs / logs, run kat1c.py on the known-answer cell, final121c.sh, and clean the gs15 temp dirs.
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121; R=/SSD/actquant_rloop/E-0121
while true; do
  N=$($SSH "n=0; for f in $R/logs_cc*.log; do grep -q 'all cells finished' \$f && n=\$((n+1)); done; echo \$n" 2>/dev/null | tail -1)
  P=$($SSH "ls $R/grid1c/m*/pu_*.jsonl 2>/dev/null | wc -l" 2>/dev/null | tail -1)
  echo "[fin1c] $(date '+%m-%d %T') workers_finished ${N:-?}/6 pu_files ${P:-?}"
  if [ "${N:-0}" = 6 ]; then
    mkdir -p $A/grid1c; rsync -a --exclude 'e67_*' -e "$RS" gs02-gs15:$R/grid1c/ $A/grid1c/; rsync -a -e "$RS" gs02-gs15:$R/jobs_gs15.jsonl gs02-gs15:$R/logs $A/
    python3 code/kat1c.py $A/grid/m96/K3-S20_pm.jsonl $A/grid1c/m96/K3-S20_pm.jsonl > results/probes/p1c_kat.txt 2>&1
    bash code/final121c.sh 2>&1 | tail -3
    $SSH "docker exec aqrl_main bash -c 'cd $R && rm -rf vllm_cache triton lock lock1c grid1c/m*/e67_* grid/m*/e67_*'"
    echo "[fin1c] final done $(date)"; break
  fi
  sleep 120
done
