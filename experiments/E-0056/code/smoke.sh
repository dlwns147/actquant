#!/bin/bash
# E-0056 smoke body (run E-0056-smoke via code/job.sh on one GPU): 3 eligible events of allocation 0 (5.155) and 2 of
# allocation 5 (5.762) -> every registered arm + the sanity arms (qkS_all, r2_rebuild) -> aggregate -> results/smoke;
# then the known-answer fixtures (+ score.py on each) and code/gate.py (score.py on results/smoke, all checks -> gate.json).
set -eu -o pipefail
E=/SSD/actquant_rloop/work/rloop/experiments/E-0056
R=$E/results
S=$R/smoke
mkdir -p $S/raw/gen $S/raw/arms
H=$(cd $E && find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
echo "[smoke] code $H"
rm -rf $S/raw $S/known_answer $S/gate.json $S/per_unit.jsonl $S/metrics.json $S/breakdown.json $S/outputs.jsonl $S/registered_verdict.json $S/score_smoke.json
mkdir -p $S/raw/gen $S/raw/arms
python3 -u $E/code/gen.py --alloc 0 --out $S/raw/gen --heads $R/heads/heads.json --stop_after_eligible 3 2>&1 | grep -v "FutureWarning\|outputs = func"
python3 -u $E/code/gen.py --alloc 5 --out $S/raw/gen --heads $R/heads/heads.json --stop_after_eligible 2 2>&1 | grep -v "FutureWarning\|outputs = func"
python3 -u $E/code/arms.py --alloc 0 --gen $S/raw/gen --heads $R/heads/heads.json --out $S/raw/arms --sanity 2>&1 | grep -v "FutureWarning\|outputs = func"
python3 -u $E/code/arms.py --alloc 5 --gen $S/raw/gen --heads $R/heads/heads.json --out $S/raw/arms --sanity 2>&1 | grep -v "FutureWarning\|outputs = func"
python3 -u $E/code/aggregate.py --gen $S/raw/gen --arms $S/raw/arms --heads $R/heads --out $S --allocs 0,5
python3 -u $E/code/known_answer.py --out $S/known_answer
for F in A B; do (cd /SSD/actquant_rloop/work/rloop && python3 scripts/score.py experiments/E-0056 --results results/smoke/known_answer/$F > $S/known_answer/score_$F.json); done
cd $E && python3 -u $E/code/gate.py --smoke_hash $H
echo "[smoke] done"
