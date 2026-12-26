#!/bin/bash
# in the container: run198h.sh H4_0 | H3_0 | HL_0 | E_H4 ..   step 1e. H4: cmp191 + brj190 at KV 4 bit (as run198n.sh); H3, HL: joint197.py (as run198.sh)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; W=$A/E-0198; mkdir -p $W/out $W/logs; cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $W; nvidia-smi -L; [ "${E170_DM:-}" = 1 ] || exit 2
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 TRITON_CACHE_DIR=/tmp/triton_198h_$1 PYTHONDONTWRITEBYTECODE=1; rc=0
for j in "$@"; do export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$j.json'))['rows']))")
 case $j in *H4*) E190_ARM=rsr E190_KV=U4 E169_KVW=4 python -u -c "import cmp191,brj190;brj190.BR.main()" --spec specs/$j.json --out out/$j.jsonl > logs/$j.log 2>&1;; *) python -u $X/E-0197/code/joint197.py --spec specs/$j.json --out out/$j.jsonl > logs/$j.log 2>&1;; esac && { grep "brj190\]\|^\[j107\]\|done" logs/$j.log | tail -3 | cut -c1-400; echo "$j ok"; } || { tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; rc=1; }; done
[ $rc = 0 ] && echo "JOB DONE"; exit $rc
