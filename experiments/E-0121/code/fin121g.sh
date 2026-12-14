#!/bin/bash
# E-0121 p1b finisher (login node, light): one line per 120 s poll of the gs15 workers; when all three said "all cells finished",
# pull rows / anchors / plans from gs15 into /data-store1 (grid rows stay there), then final121.sh (ana121 + tab121 -> results/).
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121; R=/SSD/actquant_rloop/E-0121
pull() { rsync -a --exclude 'e67_*' --exclude triton --exclude vllm_cache -e "$RS" gs02-gs15:$R/grid/ $A/grid/; rsync -a --exclude 'e67_*' -e "$RS" gs02-gs15:$R/anchors/ $A/anchors/; rsync -a -e "$RS" gs02-gs15:$R/plans/ $A/plans/; rsync -a -e "$RS" gs02-gs15:$R/jobs_gs15.jsonl gs02-gs15:$R/logs gs02-gs15:$R/lock $A/ 2>/dev/null; }
while true; do
  L=$($SSH "n=\$(ls $R/grid/m*/pu_*.jsonl 2>/dev/null | wc -l); f=\$(grep -l 'all cells finished' $R/logs_wk*.log 2>/dev/null | wc -l); echo \$n \$f; tail -qn1 $R/logs_wk*.log | cut -c1-120" 2>&1 | tr '\n' '|')
  echo "[fin121g] $(date '+%m-%d %T') pu_files/workers_finished $L"
  set -- ${L%%|*}; if [ "$2" = 3 ]; then pull; bash code/final121.sh 2>&1 | tail -3; echo "[fin121g] final done $(date)"; break; fi
  sleep 120
done
