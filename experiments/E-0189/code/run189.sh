#!/bin/bash
# run189.sh TAG...: free generation; TAG = <n|q>-<PLAN>_<00..07|smoke>, n = nearest rounding (GGA+PW's codec), q = quad dither. Output out/TAG.jsonl.
X=/SSD/actquant_rloop/E-0189
for t in "$@"; do
  c=${t%%-*}; s=${t#*-}; export E168_PLAN=$X/plans/${s%%_*}.pt; cd /SSD/actquant_rloop/E-0187; source code/env187.sh
  [ $c = n ] && export E170_DM=0 || export E170_DM=1
  export PYTHONPATH=$X/code:$PYTHONPATH; cd $X
  export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$s.json'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_189_$t
  python -u -c "import sys,runpy,br184q; assert br184q.__file__.startswith('$X'); sys.argv=['br185.py','--spec','specs/$s.json','--out','out/$t.jsonl']; runpy.run_path('/SSD/actquant_rloop/E-0187/code/br185.py',run_name='__main__')" > logs/$t.log 2>&1 || { tail -5 logs/$t.log; exit 1; }
  echo "$t DM=$E170_DM ok"
done
