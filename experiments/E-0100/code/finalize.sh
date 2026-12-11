#!/bin/bash
# E-0100 finalize: CPU job in the tf5 container -> results/{per_unit.jsonl,outputs.jsonl,metrics.json,verdict_record.json,tables.md,inventory.json,finalize.done}; then score.py on the login node (light).
set -eu
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0100
bash code/sjob.sh E-0100-finalize cpu "python -u /SSD/actquant_rloop/work/rloop/experiments/E-0100/code/finalize100.py /SSD/actquant_rloop/work/rloop/experiments/E-0100/results" 
echo "when the job has ended (rc 0, results/finalize.done present): cd ../.. && python scripts/score.py experiments/E-0100 --out experiments/E-0100/verdict.json"
