#!/bin/bash
# smoke.sh: (1) sanity95.py (CPU) (2) per model (given as args), arm awqonly, the 2 smoke (train) items: nothink greedy 1K + think cap 2048 (finished completions) and think cap 256 (capped).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0095 || exit 1
rc=0
for K in "$@"; do
  for cap in 2048 256; do
    R=think:sample:$cap; [ $cap = 2048 ] && R=nothink:greedy:1024,think:sample:2048
    bash code/runm.sh $K awqonly results/smoke/raw/$K/cap$cap $R --smoke --bs 2 || rc=1
  done
done
exit $rc
