#!/bin/bash
# knap / grid rest lane (timing of these two arms = the first 8 items of each cell, rerun on engine93x, then their rest at plan6.json's n)
E91=/SSD/actquant_rloop/work/rloop/experiments/E-0091; R=/SSD/actquant_rloop/E-0091/raw6; rc=0
claim() { local q=$1; shift; ( flock 9; for u in "$@"; do grep -qx "$u" $R/q_$q.claimed 2>/dev/null || { echo "$u" >> $R/q_$q.claimed; echo "$u"; break; }; done ) 9>$R/q_$q.lock; }
while x=$(claim kt knap5.155 grid5.155); [ -n "$x" ]; do
  (source $E91/code/env_dense6.sh; cd $TF5; timeout 3600 python -u $E91/code/run91d.py --arm $x --out $R --sel timing --B 32) || rc=1
  T=$(python3 -c "import json; print(json.load(open('$E91/results/plan6.json'))['unit_timeout']['dense:$x'])")
  (source $E91/code/env_dense6.sh; cd $TF5; timeout $T python -u $E91/code/run91d.py --arm $x --out $R --sel rest --B 32) || rc=1
done
exit $rc
