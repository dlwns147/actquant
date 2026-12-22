#!/bin/bash
# run190g.sh ARM...: E-0189 plans on the long forced texts, with run189.sh's engine setup (n- nearest, q- quad). Output E-0190/out/f/g_ARM.jsonl
X=/SSD/actquant_rloop/E-0189; O=/SSD/actquant_rloop/E-0190; mkdir -p $O/out/f
for t in "$@"; do a=$t; [ $t = smoke ] && a=n-G7
  export E168_PLAN=$X/plans/${a#*-}.pt; cd /SSD/actquant_rloop/E-0187; source code/env187.sh; [ ${a%%-*} = n ] && export E170_DM=0 || export E170_DM=1
  export PYTHONPATH=$X/code:$PYTHONPATH E93_MF=36 TRITON_CACHE_DIR=/tmp/triton_190g_$a; cd $O
  python -u -c "import sys,runpy,br184q; assert br184q.__file__.startswith('$X'); sys.argv=['br185.py','--spec','specs/g_$t.json','--out','out/f/g_$t.jsonl']; runpy.run_path('/SSD/actquant_rloop/E-0187/code/br185.py',run_name='__main__')" > logs/g_$t.log 2>&1 || { tail -15 logs/g_$t.log; exit 1; }
  echo "$t DM=$E170_DM ok"; done
