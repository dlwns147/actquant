#!/bin/bash
# E-0121 p1 (4) grid job: grid121.sh <cell> [<cell> ...]; each cell = 120 pilot items x k 0,1,2, cap 16,384, max-seqs 128, util 0.85, then scored
# (score118 = finalize87) into grid/m<M>/pu_<tag>.jsonl. cwd /SSD/actquant_rloop/E-0121 (env121v.sh).
export TRITON_CACHE_DIR=/tmp/triton
for c in "$@"; do
  IFS='|' read TAG ARGS ENVS <<< "$(python code/cell121.py $c)"; M=${c##*:}; O=${OUTROOT:-grid}/m$M; mkdir -p $O/logs
  echo "== $(date +%T) cell $c -> $TAG $ARGS [$ENVS]"
  env $ENVS python -u code/run121.py $ARGS --items items/pilot118.json --k 0,1,2 --cap 16384 --max-seqs ${MAXSEQS:-128} --util ${UTIL:-0.85} --out $O --tag $TAG > $O/logs/$TAG.log 2>&1
  echo "rc $? $(grep -h '\[run121\] done' $O/logs/$TAG.log | tail -1 | cut -c1-300)"
  rm -rf $O/e67_*
  (source code/env121s.sh; cd /SSD/actquant_rloop/E-0121 && python code/score121.py $O/${TAG}_pm.jsonl --out $O/pu_$TAG.jsonl) 2>&1 | tail -1
done
echo "== done $(date +%T)"
