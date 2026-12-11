#!/bin/bash
# kv2_chain.sh <k>: E-0090 items shard k/2 -> then new200 (all) if this job is the first to finish (mkdir claim); the other job stops. Resume-safe by item id.
R=/SSD/actquant_rloop/E-0097/raw; K=$1
python -u $E97/code/run97.py --arm kv2 --out $R --sel all --shard $K/2 --tag _e90s$K || exit $?
if mkdir /SSD/actquant_rloop/E-0097/kv2_new200.claim 2>/dev/null; then
  echo "claimed new200 (shard $K finished first)"
  python -u $E97/code/run97.py --arm kv2 --out $R --sel all --items $E97/results/items/new200.json --tag _new200 || exit $?
else echo "new200 already claimed by the other job"; fi
