#!/bin/bash
# run190n.sh TAG...: residual norms (rec190n.py) for rec_cal_00 / rec_cal_01, same call as run190w.sh rec. The large record files it rewrites under out/rec190n are duplicates of out/rec190w and are deleted here. cwd E-0190
set -eu; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; E=/SSD/actquant_rloop/E-0187; R=/SSD/actquant_rloop/E-0190; mkdir -p $R/out/rec190n
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E187R_ROWS=R0 E187R_SNAPH=$E/results/heads187r.json
for T in "$@"; do S=$E/specs/$T.json; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
  (cd $E && python -u $C/rec190n.py --spec $S --out $R/out/rec190n/$T.jsonl --no-graph > $R/logs/w_recn_$T.log 2>&1) || { tail -n 25 $R/logs/w_recn_$T.log; exit 1; }
  grep -a "rec190n\]" $R/logs/w_recn_$T.log; rm -f $R/out/rec190n/$T.jsonl.rec_*.pt $R/out/rec190n/$T.jsonl.gdnw.pt; done
