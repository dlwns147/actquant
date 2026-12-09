#!/bin/bash
# E-0060 finalize: every full job ended done (jobs.jsonl end lines) -> code/finalize.py (complete per_unit.jsonl, outputs.jsonl,
# metrics.json; 100 items per E-0022 config x task, 50 per fp16 task) -> results/finalize.done listing the run ids used.
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0060; cd $E
RIDS="E-0060-full-knap7 E-0060-full-band_5.762_00 E-0060-full-band_5.762_01 E-0060-full-band_5.762_02 E-0060-full-fp16"
for r in $RIDS; do python3 -c "import json,sys; L=[json.loads(x) for x in open('jobs.jsonl')]; e=[x for x in L if x.get('run_id')=='$r' and 'rc' in x]; sys.exit(0 if e and e[-1]['status']=='done' else 1)" || { echo "$r not done"; exit 1; }; done
rm -f results/finalize.done
python3 code/finalize.py results results/raw --expect 100 | tee results/finalize.log
echo $RIDS | tr ' ' '\n' > results/finalize.done
