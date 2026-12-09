#!/bin/bash
# E-0067 finalize: grade HE+, merge the two probe halves, run analysis.py -> results/{per_unit.jsonl, metrics.json, table.md}
set -e
cd /SSD/actquant_rloop/work/rloop; source experiments/E-0067/code/env.sh; R=$E67/results; cd $E67/code
for a in fp gga-rtn gga+pw-rtn; do [ -s $R/raw/$a.info.json ]; done
for a in fp gga-rtn gga-weyl gga+pw-rtn gga+pw-weyl pace48; do [ -s $R/raw/$a.info.json ] || { echo "missing dev $a"; exit 2; }; done
python heplus_grade.py $R/heplus/fp.jsonl $R/heplus/gga-rtn.jsonl $R/heplus/gga+pw-rtn.jsonl > $R/heplus/grade.log
mkdir -p $R/tf/all
cp $R/tf/A/tf_*.npz $R/tf/all/; cp $R/tf/B/tf_gga+pw-*.npz $R/tf/all/
python analysis.py $R --tf $R/tf/all --heplus $R/heplus > $R/analysis.log 2>&1
cd /SSD/actquant_rloop/work/rloop && python scripts/score.py experiments/E-0067 --out experiments/E-0067/verdict.json > $R/score.out 2>&1 || true
grep -h '"run_id": "E-0067-chain' $E67/jobs.jsonl | grep '"status"' > $R/finalize.done
echo ok
