#!/bin/bash
# in the container: run198.sh ARM_k .. | check   (settings = E-0194 run115c.sh: HX1017, HX1017_u2; own specs, outputs and logs)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0197/code; W=$A/E-0198; mkdir -p $W/out/results $W/logs
cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $W; nvidia-smi -L; [ "${E170_DM:-}" = 1 ] || exit 2
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 TRITON_CACHE_DIR=/tmp/triton_198 PYTHONDONTWRITEBYTECODE=1
run() { local j=$1; shift; [ -s out/$j.jsonl.info.json ] && [ -s out/$j.jsonl.j107.npz ] && { echo "$j there"; return 0; }; export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$j.json'))['rows']))")
 python -u $C/joint197.py --spec specs/$j.json --out out/$j.jsonl "$@" > logs/$j.log 2>&1 && { grep "^\[j107\]\|br185\] done" logs/$j.log | cut -c1-700; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 6 | cut -c1-900; tail -n 20 logs/$j.log | cut -c1-600; echo "$j FAIL"; return 1; }; }
rc=0; for j in "$@"; do [ $j = checkAP ] && { python3 $X/E-0198/code/mk198ap.py check || rc=1; continue; }; [ $j = check ] && { python3 $X/E-0198/code/mk198.py check || rc=1; continue; }; run $j --stat-from 100000 || rc=1; done; [ $rc = 0 ] && echo "JOB DONE"; exit $rc
