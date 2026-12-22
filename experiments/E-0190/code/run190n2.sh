#!/bin/bash
# run190n2.sh TAG...: run190n.sh, but every large record file goes to the node-local /tmp of the container (project quota full on 12-23 05:44); only resid.npz is copied out. cwd E-0190
set -eu; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; E=/SSD/actquant_rloop/E-0187; R=/SSD/actquant_rloop/E-0190; mkdir -p $R/out/rec190n
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E187R_ROWS=R0 E187R_SNAPH=$E/results/heads187r.json
for T in "$@"; do mkdir -p /tmp/recn; S=$E/specs/$T.json; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
  (cd $E && python -u $C/rec190n.py --spec $S --out /tmp/recn/$T.jsonl --no-graph > $R/logs/w_recn_$T.log 2>&1) || { tail -n 25 $R/logs/w_recn_$T.log; exit 1; }
  grep -a "rec190n\]" $R/logs/w_recn_$T.log; cp /tmp/recn/$T.jsonl.resid.npz $R/out/rec190n/; rm -rf /tmp/recn; done
