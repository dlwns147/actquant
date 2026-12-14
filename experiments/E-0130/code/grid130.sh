#!/bin/bash
# E-0130: grid130.sh <cell> ; cell = <kv>:<state>:<M> (kv PK|K3, state ALL16). 120 pilot items x k=$KS (default 0), cap 16,384, max-seqs 128, util 0.85 (= E-0121 grid121.sh).
# cwd /SSD/actquant_rloop/E-0121 (env121g.sh). OUTROOT default grid130. N=<n> limits to the n longest prompts (smoke).
export TRITON_CACHE_DIR=/tmp/triton130
c=$1; IFS='|' read TAG ARGS ENVS <<< "$(python code/cell130.py $c)"; M=${c##*:}; O=${OUTROOT:-grid130}/m$M; mkdir -p $O/logs
echo "== $(date +%T) cell $c -> $TAG $ARGS [$ENVS]"
env $ENVS E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 python -u code/run121.py $ARGS --items items/pilot118.json --k ${KS:-0} --cap 16384 ${N:+--n $N} --max-seqs 128 --util 0.85 --out $O --tag $TAG > $O/logs/$TAG.log 2>&1
echo "rc $? $(grep -h '\[run121\] done' $O/logs/$TAG.log | tail -1 | cut -c1-300)"
rm -rf $O/e67_*
(source code/env121s.sh; cd /SSD/actquant_rloop/E-0121 && python code/score121.py $O/${TAG}_pm.jsonl --out $O/pu_$TAG.jsonl) 2>&1 | tail -1
