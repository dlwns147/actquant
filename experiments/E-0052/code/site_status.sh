#!/bin/bash
# actquant site probe for scripts/watch.py on the cluster login node (Slurm + gs15 lanes): storage quota warning; gs15
# runs that ended without an end line; gs15 /SSD over 97%.
q=$(quota -w 2>/dev/null | awk 'NR>2 && $3+0>0 {u=$2; l=$3; gsub(/[^0-9]/,"",u); gsub(/[^0-9]/,"",l); if (u/l > 0.9) printf "%s %.0f%%\n", $1, 100*u/l}')
[ -n "$q" ] && echo "stall storage quota over 90%: $q"
# gs15 (tools/gs15/), one ssh call. A run ends with an .rc file ("<rc> <start> <end>"):
#   aqrl_main runs (E-0052 on): gs15:/NAS/SJ/actquant/rloop/experiments/<E>/results/logs/<run_id>.rc; a <run_id>.pid with
#     no .rc whose process is gone from aqrl_main (killed, container restarted) is reported as "EXIT lost";
#   legacy per-run containers (E-0050 / E-0051): /SSD/actquant_rloop/<E>/runs/<run_id>.rc.
# Prints "end <run_id> EXIT <rc>" for each run that this project's experiments/<E>/jobs.jsonl knows and has no end line
# for yet (watch.py wakes on it; pull.sh <E> brings the log back).
g=$(timeout 60 ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ConnectTimeout=15 -o BatchMode=yes gs02-gs15 bash -s 2>/dev/null <<'REMOTE'
for f in /SSD/actquant_rloop/E-*/runs/*.rc; do [ -f "$f" ] || continue; e=${f#/SSD/actquant_rloop/}; echo "rc ${e%%/*} $(basename "$f" .rc) $(cat "$f")"; done
docker exec -i aqrl_main bash -s <<'MAIN'
for f in /NAS/SJ/actquant/rloop/experiments/E-*/results/logs/*.rc; do [ -f "$f" ] || continue; e=${f#/NAS/SJ/actquant/rloop/experiments/}; echo "rc ${e%%/*} $(basename "$f" .rc) $(cat "$f")"; done
for f in /NAS/SJ/actquant/rloop/experiments/E-*/results/logs/*.pid; do [ -s "$f" ] || continue; [ -f "${f%.pid}.rc" ] && continue
  e=${f#/NAS/SJ/actquant/rloop/experiments/}; e=${e%%/*}; r=$(basename "$f" .pid); p=$(cat "$f")
  tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "AQRL_RUN=$r" || echo "lost $e $r"
done
MAIN
echo "df $(df --output=pcent /SSD | tail -1 | tr -dc 0-9)"
REMOTE
)
echo "$g" | while read -r kind e rid rc rest; do
  case "$kind" in
    rc|lost) f=experiments/$e/jobs.jsonl
        [ "$kind" = lost ] && rc="lost (no .rc and no live process in aqrl_main: killed or container restarted)"
        python3 - "$f" "$rid" <<'PY' && echo "end $rid EXIT $rc"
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
    df) [ -n "$e" ] && [ "$e" -gt 97 ] && echo "stall gs15 /SSD ${e}% used (over 97%): drop unused models / legacy folders" ;;
  esac
done
exit 0
