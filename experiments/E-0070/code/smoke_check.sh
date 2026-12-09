#!/bin/bash
# Smoke check (exec_3: run ids smoke3-*, aggregate with the sanity gate): aggregate the 2 dev documents per model through the production aggregate, run score.py on results/smoke,
# record the code hash. usage: bash code/smoke_check.sh
set -e
cd /SSD/actquant_rloop/work/rloop/experiments/E-0070
source code/env.sh
for r in E-0070-smoke3-4b-main E-0070-smoke3-4b-w E-0070-smoke3-2b-main E-0070-smoke3-2b-w; do
  grep -q "\"run_id\": \"$r\", \"status\": \"done\"" jobs.jsonl || { echo "not done: $r"; exit 1; }; done
python -W ignore code/aggregate.py --raw 4b=results/smoke/raw_4b-main+results/smoke/raw_4b-w \
  --raw 2b=results/smoke/raw_2b-main+results/smoke/raw_2b-w --clock results/clock.json --docs results/dev_ids.pt \
  --out results/smoke --expect_n 2 --expect_streams pert,kvswap,recip,wpert,wkvswap,wrecip > results/smoke/aggregate_out.json
cd /SSD/actquant_rloop/work/rloop
python scripts/score.py experiments/E-0070 --results results/smoke > experiments/E-0070/results/smoke/score_out.json
cd experiments/E-0070
find code -type f | sort | xargs sha256sum | sha256sum > results/smoke/code_hash.txt
python - <<'PY'
import json
s = json.load(open("results/smoke/score_out.json"))
print("verdict", s["verdict"], "problems", s["problems"], "lock_ok", s["lock_ok"])
for c in s["checks"]:
    print(c["role"], c["metric"], c["group"], "value", c["value"], "status", c["status"], "n", c["n"])
PY
cat results/smoke/code_hash.txt
