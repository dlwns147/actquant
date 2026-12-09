#!/bin/bash
# E-0076 endpoint 2: thinking sampled 16K on exactly the arms that pass the registered gate (code/gate76.py), one detached
# lane per PI-assigned GPU (0, 4, 5, 7), arms dealt round-robin; arms of a lane run one after another inside think.sh.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0076 || exit 1
out=$(python3 code/gate76.py) || { echo "launch refused: the first stage is not complete (problems above); nothing started" >&2; exit 2; }
[ -n "$out" ] || { echo "first stage complete; no arm passes the gate" >&2; exit 0; }
mapfile -t ARMS <<< "$out"
# an arm already launched (running or done) must not be started twice: two jobs would append to one rows file
python3 - "${ARMS[@]}" <<'P' || exit 4
import json, sys
last = {}
for l in open("jobs.jsonl"):
    if l.strip():
        d = json.loads(l); last[d["run_id"]] = d.get("status") or last.get(d["run_id"])
bad = {a: last[f"E-0076-think-{a}"] for a in sys.argv[1:] if last.get(f"E-0076-think-{a}") in ("running", "done")}
sys.exit(f"launch refused: already launched {bad}; nothing started" if bad else 0)
P
GP=(0 4 5 7); declare -A L
for i in "${!ARMS[@]}"; do g=${GP[$((i % 4))]}; L[$g]="${L[$g]:-} ${ARMS[$i]}"; done
for g in "${GP[@]}"; do
  [ -n "${L[$g]:-}" ] || continue
  m=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) || exit 5
  [ "$m" -lt 1024 ] || { echo "launch refused: GPU $g has $m MiB in use; nothing started" >&2; exit 5; }
done
for g in "${GP[@]}"; do
  [ -n "${L[$g]:-}" ] || continue
  setsid nohup bash code/think.sh $g ${L[$g]} > results/logs/lane_think_g$g.out 2>&1 &
  echo "GPU $g:${L[$g]}"
done
