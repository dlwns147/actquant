#!/bin/bash
# actquant site probe for scripts/watch.py (Slurm + gs15 lanes): storage quota warning; gs15 runs that ended without an
# end line; gs15 /SSD over 97%.
q=$(quota -w 2>/dev/null | awk 'NR>2 && $3+0>0 {u=$2; l=$3; gsub(/[^0-9]/,"",u); gsub(/[^0-9]/,"",l); if (u/l > 0.9) printf "%s %.0f%%\n", $1, 100*u/l}')
[ -n "$q" ] && echo "stall storage quota over 90%: $q"
# gs15 lanes (8 GPUs, dedicated, D-064): idle gs15:gpuN when util < 5% and < 1 GB used (other users' jobs count as busy).
# gs15 (E-0046, tools/gs15/): one ssh call. Also job.sh runs: an EXIT line in experiments/<E>/results/logs/<run_id>.log on gs15. Every run started by tools/gs15/run.sh writes
# /SSD/actquant_rloop/<E>/runs/<run_id>.rc ("<rc> <start> <end>") when it ends. Print "end <run_id> EXIT <rc>" for each
# one whose experiment's jobs.jsonl has no end line for it yet (watch.py wakes on it; pull.sh <E> brings the log back).
g=$(timeout 60 ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ConnectTimeout=15 -o BatchMode=yes gs02-gs15 \
  'for f in /SSD/actquant_rloop/E-*/runs/*.rc; do [ -f "$f" ] || continue; e=${f#/SSD/actquant_rloop/}; echo "rc ${e%%/*} $(basename "$f" .rc) $(cat "$f")"; done
   W=/SSD/actquant_rloop/work/rloop/experiments; for f in $(find $W/E-*/results/logs /SSD/actquant_rloop/E-*/logs -name "*.log" -mtime -2 2>/dev/null | xargs -r grep -l "^EXIT "); do e=${f#$W/}; e=${e#/SSD/actquant_rloop/}; echo "rc ${e%%/*} $(basename "$f" .log) $(grep "^EXIT " "$f" | tail -1 | cut -d" " -f2)"; done
   nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | while IFS=", " read -r i u m; do echo "gpu $i $u $m"; done
   echo "df $(df --output=pcent /SSD | tail -1 | tr -dc 0-9)"' 2>/dev/null)
echo "$g" | while read -r kind e rid rc rest; do
  case "$kind" in
    rc) f=experiments/$e/jobs.jsonl
        python3 - "$f" "$rid" <<'PY' && echo "end $rid EXIT $rc"
import json, sys
try: lines = open(sys.argv[1]).read().splitlines()
except OSError: lines = []
for l in lines:
    try: x = json.loads(l)
    except ValueError: continue
    if x.get("run_id") == sys.argv[2] and (x.get("event") == "end" or x.get("status") in ("done", "failed", "unknown")): sys.exit(1)
sys.exit(0)
PY
        ;;
    gpu) [ "${rid:-0}" -lt 5 ] && [ "${rc:-0}" -lt 1000 ] && echo "idle gs15:gpu$e (no job)"
         [ "${rid:-0}" -lt 5 ] && [ "${rc:-0}" -ge 1000 ] && echo "idle gs15:gpu$e (memory held, 0% use: hung?)" ;;
    df) [ -n "$e" ] && [ "$e" -gt 97 ] && echo "stall gs15 /SSD ${e}% used (over 97%): clean.sh closed experiments, drop unused models" ;;
  esac
done
# Shared queue (Slurm, D-064): our aqrl_ jobs queued + running per pool vs sites.md "Shared queue:" (4 each).
for qn in "A100-80GB,H200 4" "H200-ZT,H200-PCIe-ZT,B200-ZT 4" "RTXPro6000 4"; do set -- $qn
  k=$(squeue -h -u "$USER" -p "$1" -o %j 2>/dev/null | grep -c '^aqrl_')
  [ "$k" -lt "$2" ] && echo "idle shared:$1 ($k of $2)"; done
exit 0
