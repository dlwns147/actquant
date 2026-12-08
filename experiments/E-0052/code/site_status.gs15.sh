#!/bin/bash
# actquant site probe for scripts/watch.py of a PI running INSIDE aqrl_main on gs15 (process/sites.md "## gs15").
# Local only (no ssh, no docker). Run from the project root /NAS/SJ/actquant/rloop. Lines (watch.py conditions):
#   end <run_id> EXIT <rc>   a run of experiments/<E>/jobs.jsonl ended (logs/<run_id>.rc) and has no end line yet, or its
#                            .pid process is gone without an .rc ("EXIT lost ..."); legacy /SSD/actquant_rloop/<E>/runs/*.rc too
#   idle gs15 gpu<ids> ...   a live run whose GPUs all hold < 1 GB (it uses none of its lane)
#   stall ...                /SSD over 97% used, or /NAS with < 50 GB free
P=${AQRL_PROJ:-/NAS/SJ/actquant/rloop}; cd "$P" 2>/dev/null || { echo "stall gs15 probe: no project $P"; exit 0; }
mem=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null)
{
for f in /SSD/actquant_rloop/E-*/runs/*.rc; do [ -f "$f" ] || continue; e=${f#/SSD/actquant_rloop/}; echo "rc ${e%%/*} $(basename "$f" .rc) $(cat "$f")"; done
for f in experiments/E-*/results/logs/*.rc; do [ -f "$f" ] || continue; e=${f#experiments/}; echo "rc ${e%%/*} $(basename "$f" .rc) $(cat "$f")"; done
for f in experiments/E-*/results/logs/*.pid; do [ -s "$f" ] || continue; [ -f "${f%.pid}.rc" ] && continue
  e=${f#experiments/}; e=${e%%/*}; r=$(basename "$f" .pid); p=$(cat "$f")
  if tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "AQRL_RUN=$r"; then
    g=$(tr '\0' '\n' < /proc/$p/environ | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
    echo "live $e $r $g"
  else echo "lost $e $r"; fi
done
} | while read -r kind e rid rc rest; do
  case "$kind" in
    live) used=0; for i in ${rc//,/ }; do m=$(echo "$mem" | awk -F', *' -v i="$i" '$1 == i {print $2}'); [ "${m:-0}" -ge 1024 ] && used=1; done
          [ -n "$rc" ] && [ $used = 0 ] && echo "idle gs15 gpu$rc ($e $rid runs but holds < 1 GB there)" ;;
    rc|lost) [ "$kind" = lost ] && rc="lost (no .rc and no live process in aqrl_main: killed or container restarted)"
        python3 - "experiments/$e/jobs.jsonl" "$rid" <<'PY' && echo "end $rid EXIT $rc"
import json, sys
try: lines = open(sys.argv[1]).read().splitlines()
except OSError: sys.exit(1)
known = False
for l in lines:
    try: x = json.loads(l)
    except ValueError: continue
    if x.get("run_id") != sys.argv[2]: continue
    known = True
    if x.get("event") == "end" or x.get("status") in ("done", "failed", "unknown"): sys.exit(1)
sys.exit(0 if known else 1)
PY
        ;;
  esac
done
s=$(df --output=pcent /SSD 2>/dev/null | tail -1 | tr -dc 0-9); [ -n "$s" ] && [ "$s" -gt 97 ] && echo "stall gs15 /SSD ${s}% used (over 97%)"
n=$(df --output=avail -BG /NAS 2>/dev/null | tail -1 | tr -dc 0-9); [ -n "$n" ] && [ "$n" -lt 50 ] && echo "stall gs15 /NAS only ${n} GB free"
exit 0
