#!/bin/bash
# Tables from the raw rows (also partial); results/finalize.done only when every arm has its 200 items. Exit 4 = an arm is short.
# finalize.sh [--smoke]: smoke rows -> results/smoke/.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0090; source code/env.sh
if [ "${1:-}" = --smoke ]; then python code/finalize90.py /SSD/actquant_rloop/E-0090/raw_smoke results/smoke --smoke > results/smoke/finalize.out 2>&1; exit $?; fi
python code/finalize90.py $RAW results > results/finalize.log 2>&1; rc=$?
[ $rc = 0 ] || { echo "finalize90 rc $rc (see results/finalize.log)"; exit $rc; }
{ echo "finalized $(date -Is)"; grep -o '"run_id": "E-0090-[AB]-[^"]*"' jobs.jsonl | sort -u | cut -d'"' -f4; } > results/finalize.done
