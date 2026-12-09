#!/bin/bash
# E-0070: raw outputs of the four full-run processes -> results/{per_unit.jsonl, metrics.json, outputs.jsonl};
# checks completeness and the sanity conditions, then marks results/finalize.done with the run ids used.
set -e
cd /SSD/actquant_rloop/work/rloop/experiments/E-0070
source code/env.sh
RIDS="E-0070-full-4b-main E-0070-full-4b-w E-0070-full-2b-main E-0070-full-2b-w"
for r in $RIDS; do grep -q "\"run_id\": \"$r\", \"status\": \"done\"" jobs.jsonl || { echo "not done: $r"; exit 1; }; done
for d in 4b-main 4b-w 2b-main 2b-w; do test -f $RAW70/full/$d/run.json || { echo "missing $d/run.json"; exit 1; }; done
python -W ignore code/aggregate.py --raw 4b=$RAW70/full/4b-main+$RAW70/full/4b-w --raw 2b=$RAW70/full/2b-main+$RAW70/full/2b-w \
  --clock results/clock.json --docs results/panel_ids.pt --out results
python - <<'PY'
import json
M = json.load(open("results/metrics.json"))
P = json.load(open("results/panel.json"))
for m in ("4b", "2b"):
    mm = M["models"][m]
    assert mm["n_docs"] == len(P["panel"]), (m, mm["n_docs"])
    s = mm["sanity"]
    assert s["noop_fp"]["identical"] and s["noop_pert"]["identical"], (m, s)
    assert s["fp_equal_across_processes"] is True, (m, s)
    assert s["step0_excess_pert_maxabs"] == 0.0, (m, s)
    assert set(mm["streams"]) == {"pert", "kvswap", "recip", "wpert", "wkvswap", "wrecip"}, mm["streams"]
print("finalize checks pass; claim:", M["claim"]["verdict"], "revival_W5_10 flag:", M["revival_W5_10"]["flag"])
PY
echo "$RIDS" > results/finalize.done
echo "$RAW70/full (per-step arrays of the full run; outside the project, ~size in report)" > results/raw_pointer.txt
