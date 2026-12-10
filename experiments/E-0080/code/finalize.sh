#!/bin/bash
# raw -> per_unit.jsonl / metrics.json / tables.md; finalize.done only when all 144 cells (or an OOM record) and 12 parity arms exist.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0080; source code/env.sh
for f in kv16 kv4 kv2 kvprog parity wdense; do grep -q "\"run_id\": \"E-0080-$f\", \"event\": \"end\", \"status\": \"done\"" jobs.jsonl || { echo "not done: $f"; exit 2; }; done
cat results/raw/parity_*.json > /dev/null && python code/finalize80.py --raw results/raw --dest results --expect > results/finalize.log 2>&1 && echo "E-0080-kv16 E-0080-kv4 E-0080-kv2 E-0080-kvprog E-0080-parity E-0080-wdense" > results/finalize.done
