#!/bin/bash
# actquant site probe for scripts/watch.py (Slurm + gs15 lanes): storage quota warning; gs15 runs that ended without an
# end line; gs15 /SSD over 97%.
q=$(quota -w 2>/dev/null | awk 'NR>2 && $3+0>0 {u=$2; l=$3; gsub(/[^0-9]/,"",u); gsub(/[^0-9]/,"",l); if (u/l > 0.9) printf "%s %.0f%%\n", $1, 100*u/l}')
[ -n "$q" ] && echo "stall storage quota over 90%: $q"
# gs15 (E-0046, tools/gs15/): one ssh call. Every run started by tools/gs15/run.sh writes
# /SSD/actquant_rloop/<E>/runs/<run_id>.rc ("<rc> <start> <end>") when it ends. Print "end <run_id> EXIT <rc>" for each
# one whose experiment's jobs.jsonl has no end line for it yet (watch.py wakes on it; pull.sh <E> brings the log back).
# Runs in the persistent container aqrl_main (E-0052) also leave runs/<run_id>.pid: one with no .rc whose process is gone
# from aqrl_main (killed, container restarted) is printed as "end <run_id> EXIT lost ...".
g=$(timeout 60 ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ConnectTimeout=15 -o BatchMode=yes gs02-gs15 bash -s 2>/dev/null <<'REMOTE'
for f in /SSD/actquant_rloop/E-*/runs/*.rc; do [ -f "$f" ] || continue; e=${f#/SSD/actquant_rloop/}; echo "rc ${e%%/*} $(basename "$f" .rc) $(cat "$f")"; done
for f in /SSD/actquant_rloop/E-*/runs/*.pid; do [ -s "$f" ] || continue; [ -f "${f%.pid}.rc" ] && continue
  e=${f#/SSD/actquant_rloop/}; e=${e%%/*}; r=$(basename "$f" .pid); p=$(cat "$f")
  docker exec -u 1001:1001 aqrl_main sh -c "tr '\\0' '\\n' < /proc/$p/environ 2>/dev/null | grep -qx AQRL_RUN=$r" 2>/dev/null || echo "lost $e $r"
done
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
except OSError: lines = []
for l in lines:
    try: x = json.loads(l)
    except ValueError: continue
    if x.get("run_id") == sys.argv[2] and (x.get("event") == "end" or x.get("status") in ("done", "failed", "unknown")): sys.exit(1)
sys.exit(0)
PY
        ;;
    df) [ -n "$e" ] && [ "$e" -gt 97 ] && echo "stall gs15 /SSD ${e}% used (over 97%): clean.sh closed experiments, drop unused models" ;;
  esac
done
exit 0
