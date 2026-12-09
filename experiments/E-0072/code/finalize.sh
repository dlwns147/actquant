#!/bin/bash
# E-0072 finalize: analysis.py over results/raw (+ E-0067 fp / pace48 / gga+pw-rtn) -> results/{per_unit.jsonl,
# metrics.json, table.md}; score.py -> verdict.json; results/finalize.done lists the run ids used.
set -e
cd /SSD/actquant_rloop/work/rloop; source experiments/E-0072/code/env.sh; R=$E72/results
for a in rtn6 weyl6 rtn7 weyl7 rtn6a weyl6a; do [ -s $R/raw/$a.info.json ] || { echo "missing $a"; exit 2; }; done
cd $E72/code && python analysis.py $R --anchor $R/anchor.pt > $R/analysis.log 2>&1
cd /SSD/actquant_rloop/work/rloop && python scripts/score.py experiments/E-0072 --out experiments/E-0072/verdict.json > $R/score.out 2>&1 || true
grep -h -E '"run_id": "E-0072-chain-(a|b2)"' $E72/jobs.jsonl | grep '"status"' > $R/finalize.done
echo ok
