#!/bin/bash
# E-0070: raw outputs of the four full-run processes -> results/{per_unit.jsonl, metrics.json, outputs.jsonl};
# checks completeness and the sanity conditions, then marks results/finalize.done with the run ids used.
set -e
cd /SSD/actquant_rloop/work/rloop/experiments/E-0070
source code/env.sh
RIDS="E-0070-full-4b-main E-0070-full-4b-w E-0070-full-2b-main E-0070-full-2b-w"
for r in $RIDS; do grep -q "\"run_id\": \"$r\", \"status\": \"done\"" jobs.jsonl || { echo "not done: $r"; exit 1; }; done
for d in 4b-main 4b-w 2b-main 2b-w; do test -f $RAW70/full/$d/run.json || { echo "missing $d/run.json"; exit 1; }; done
rm -f results/finalize.done
NP=$(python -c "import json; print(len(json.load(open('results/panel.json'))['panel']))")
# aggregate.py runs the sanity gate (full-window finite + identical no-op NLLs for every tested document, fp identical
# across processes, step-0 excess 0, n = panel size, all six streams) BEFORE it writes per_unit.jsonl / metrics.json /
# outputs.jsonl; on a failure it writes nothing but results/sanity_failed.json and exits 2 (set -e stops here).
python -W ignore code/aggregate.py --raw 4b=$RAW70/full/4b-main+$RAW70/full/4b-w --raw 2b=$RAW70/full/2b-main+$RAW70/full/2b-w \
  --clock results/clock.json --docs results/panel_ids.pt --out results --expect_n $NP \
  --expect_streams pert,kvswap,recip,wpert,wkvswap,wrecip
# second, independent read of the written sanity block; on failure the verdict rows are removed again
python - <<'PY' || { rm -f results/per_unit.jsonl results/metrics.json results/outputs.jsonl; echo "finalize checks failed: verdict rows removed"; exit 1; }
import json
M = json.load(open("results/metrics.json"))
P = json.load(open("results/panel.json"))
for m in ("4b", "2b"):
    mm = M["models"][m]
    assert mm["n_docs"] == len(P["panel"]), (m, mm["n_docs"])
    s = mm["sanity"]
    for nm in ("noop_fp", "noop_pert"):
        x = s[nm]
        assert x["identical"] and x["nonfinite_noop"] == 0 and x["nonfinite_ref"] == 0 and x["steps"] == 256 \
            and x["docs"] > 0, (m, nm, x)
    assert s["gate_pass"] is True, (m, s)
    assert s["fp_equal_across_processes"] is True, (m, s)
    assert s["step0_excess_pert_maxabs"] == 0.0, (m, s)
    assert set(mm["streams"]) == {"pert", "kvswap", "recip", "wpert", "wkvswap", "wrecip"}, mm["streams"]
print("finalize checks pass; claim:", M["claim"]["verdict"], "revival_W5_10 flag:", M["revival_W5_10"]["flag"])
PY
echo "$RIDS" > results/finalize.done
echo "$RAW70/full (per-step arrays of the full run; outside the project, ~size in report)" > results/raw_pointer.txt
