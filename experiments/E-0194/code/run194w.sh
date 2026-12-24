#!/bin/bash
# run194w.sh EE|RSR CHUNK...: step 15, benchmark items with the published forgetting; EE exact state, RSR = HX1017 7 MB (specs of their first runs) -> E-0194/w/ARM_CHUNK.jsonl. Env MFN = only the first rows (smoke)
set -u; A=/SSD/actquant_rloop; cd $A/E-0190; O=$A/E-0194/w; mkdir -p $O; [ "$E170_DM" = 1 ] || exit 2; X=$1; shift
for c in "$@"; do [ $X = EE ] && S=$A/E-0187/specs/ex_$c.json || S=$A/E-0190/specs/s2RSR_$c.json; N=${X}_$c
  if [ -n "${MFN:-}" ]; then N=smoke_$X; python3 -c "import json;J=json.load(open('$S'));J['rows']=J['rows'][:$MFN];[r.update(n_end=300) for r in J['rows']];json.dump(J,open('$O/$N.json','w'))"; S=$O/$N.json; fi
  export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_194w E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0183/plans/HX1017.pt
  python -u $A/work/rloop/experiments/E-0194/code/dec194.py --spec $S --out $O/$N.jsonl > $A/E-0191/logs/w_$N.log 2>&1 || { tail -n 15 $A/E-0191/logs/w_$N.log | cut -c1-500; exit 1; }
  grep "dec194" $A/E-0191/logs/w_$N.log; echo "$N ok"; done
