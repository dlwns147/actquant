#!/bin/bash
# E-0121 p1d finisher helper (login node, light): one line per 120 s poll -> results/probes/fin1d.log. Wait condition: the 3 p1d workers
# (gs15 logs_dd*.log) all printed "all cells finished" (counted with grep -q per file, no `set --` parsing) AND every d-acc-* job has an end line.
# Then pull grid1d / acc1d / jobs / logs to the data store, compare dead520 vs dead1200 (kat1c.py), run final121d.sh, clean the gs15 temp dirs.
# usage: fin1d.sh [pattern]   (pattern default logs_dd*.log; a test run with logs_cc*.log must print 6)
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121; R=/SSD/actquant_rloop/E-0121; PAT=${1:-logs_dd*.log}; NW=${NW:-3}
cnt() { $SSH "n=0; for f in $R/$PAT; do grep -q 'all cells finished' \$f && n=\$((n+1)); done; echo \$n" 2>/dev/null | tail -1; }
acc() { $SSH "s=\$(grep -c '\"run_id\": \"d-acc-[a-z0-9]*\", \"exp\": \"E-0121\", \"event\": \"started\"' $R/jobs_gs15.jsonl); e=\$(grep -c '\"run_id\": \"d-acc-[a-z0-9]*\", \"exp\": \"E-0121\", \"event\": \"end\"' $R/jobs_gs15.jsonl); echo \$((s-e))" 2>/dev/null | tail -1; }
if [ "${TEST:-0}" = 1 ]; then echo "test: finished $(cnt) acc_running $(acc)"; exit 0; fi
while true; do
  N=$(cnt); Q=$(acc); P=$($SSH "ls $R/grid1d/m*/pu_*.jsonl 2>/dev/null | wc -l" 2>/dev/null | tail -1)
  echo "[fin1d] $(date '+%m-%d %T') workers_finished ${N:-?}/$NW acc_running ${Q:-?} pu_files ${P:-?}"
  if [ "${N:-0}" = "$NW" ] && [ "${Q:-1}" = 0 ]; then
    mkdir -p $A/grid1d $A/acc1d; rsync -a --exclude 'e67_*' -e "$RS" gs02-gs15:$R/grid1d/ $A/grid1d/; rsync -a --exclude 'e67_*' -e "$RS" gs02-gs15:$R/acc1d/ $A/acc1d/
    rsync -a -e "$RS" gs02-gs15:$R/jobs_gs15.jsonl gs02-gs15:$R/logs $A/
    python3 code/kat1c.py $A/acc1d/r1200/m96/K3-S20_pm.jsonl $A/grid1d/m96/K3-S20_pm.jsonl > results/probes/p1d_kat_dead520_vs_1200.txt 2>&1
    python3 code/kat1c.py $A/grid/m96/K3-S20_pm.jsonl $A/grid1d/m96/K3-S20_pm.jsonl > results/probes/p1d_kat_p1partial.txt 2>&1
    bash code/final121d.sh 2>&1 | tail -3
    $SSH "docker exec aqrl_main bash -c 'cd $R && rm -rf vllm_cache triton lock1d grid1d/m*/e67_* acc1d/*/m*/e67_* acc1d/e118/e67_*'"
    echo "[fin1d] final done $(date)"; break
  fi
  sleep 120
done
