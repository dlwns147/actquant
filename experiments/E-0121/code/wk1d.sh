#!/bin/bash
# E-0121 p1d grid worker (gs15, inside aqrl_main): wk1d.sh <worker id> <gpu>. Cells from code/cells1d.txt (priority order), out root grid1d, one try per
# cell (a failed cell is not retried), S32_EXTRA = dead-slot reclaim + owner check. Budget guard: a cell starts only if
# (p1d GPU-h of finished d-* jobs) + (elapsed of running d-* jobs) + EST x (running jobs + this one) <= BUDGET (14 GPU-h, EST 0.85 h/cell).
# (workers dd2 / dd4 started 22:28 with that rule; dd1 and later: elapsed + max(0, 0.75 - elapsed) per running job + 0.75 for the new cell.)
W=$1; G=$2; source /SSD/actquant_rloop/E-0121/code/env121g.sh; cd /SSD/actquant_rloop/E-0121 || exit 1
J=/SSD/actquant_rloop/E-0121/jobs_gs15.jsonl; mkdir -p lock1d logs grid1d
export OUTROOT=grid1d S32_EXTRA="E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1"
ev() { echo "{\"run_id\": \"$1\", \"exp\": \"E-0121\", \"event\": \"$2\", \"t\": $(date +%s), \"worker\": \"$W\", \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"$3}" >> $J; }
tag() { IFS=: read kv st m <<< "$1"; echo $kv-$st; }
isdone() { local f=grid1d/m${1##*:}/pu_$(tag $1).jsonl; [ -f $f ] && [ "$(wc -l < $f)" = 360 ]; }
proj() { python3 - "$J" <<'PY'
import json, sys, time
st, en = {}, {}
for l in open(sys.argv[1]):
    try: d = json.loads(l)
    except Exception: continue
    if not str(d.get('run_id', '')).startswith('d-'): continue
    if d.get('event') == 'started': st[d['run_id']] = d['t']
    if d.get('event') == 'end': en[d['run_id']] = (d['end'] - d['start']) / 3600
used = sum(en.values()); run = [r for r in st if r not in en]; now = time.time()
E = 0.75; el = [(now - st[r]) / 3600 for r in run]                 # p1d 22:3x: running jobs count elapsed + max(0, E - elapsed), not elapsed + E
print(f"{used + sum(el) + sum(max(0.0, E - x) for x in el) + E:.2f}")
PY
}
for c in $(cat code/cells1d.txt); do
  isdone $c && continue
  mkdir lock1d/${c//:/_} 2>/dev/null || continue
  p=$(proj); if python3 -c "import sys; sys.exit(0 if float('$p') <= 14.0 else 1)"; then :; else
    echo "[wk1d $W] $(date +%m-%d\ %T) budget stop at $c (projected $p GPU-h)"; ev d-stop-$W budget_stop ", \"cell\": \"$c\", \"projected\": $p"; break; fi
  rid=d-${c//:/_}; ev $rid started ", \"cell\": \"$c\", \"projected\": $p"; s=$(date +%s)
  bash code/grid121.sh $c > logs/$rid.log 2>&1; rc=$?
  ev $rid end ", \"rc\": $rc, \"start\": $s, \"end\": $(date +%s), \"rows360\": $(isdone $c && echo true || echo false)"
  echo "[wk1d $W] $(date +%m-%d\ %T) $c rc $rc done=$(isdone $c && echo y || echo n)"
done
echo "[wk1d $W] all cells finished $(date +%T)"
