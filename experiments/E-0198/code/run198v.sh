#!/bin/bash
# in the container: run198v.sh U3a_1 | U3_0   control of step 1c: KV 3 bit (KIVI) throughout on the 109 fixed texts: cmp191.py + brj190.py as E-0194 run105.sh, state and constants as run198.sh
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; W=$A/E-0198; mkdir -p $W/out $W/logs; cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $W; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 TRITON_CACHE_DIR=/tmp/triton_198u PYTHONDONTWRITEBYTECODE=1 E190_ARM=rsr; rc=0
go() { j=$1; export E190_KV=$2 E169_KVW=$3 E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/U4_${j##*_}.json'))['rows']))"); python -u -c "import cmp191,brj190;brj190.BR.main()" --spec specs/U4_${j##*_}.json --out out/$j.jsonl --stat-from 100000 > logs/$j.log 2>&1 && { grep "brj190\]" logs/$j.log | head -2 | cut -c1-300; echo "$j ok"; } || { tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; rc=1; }; }
for j in "$@"; do go $j U3 3; done      # U3a_1 on RTX 6000 Ada (the card of R3_1) must repeat R3_1 bit for bit; U3_0 on L40S pairs with U4_0
[ $rc = 0 ] && echo "JOB DONE"; exit $rc
