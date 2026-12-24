#!/bin/bash
# run194c3.sh NAME KEY: step 27, NAME = C9v (all cured but the three heads) | C9t (only the three), C9 + compensation of weak writes (cmp191.py, constants C9u), specs/fC9_KEY.json -> out/f/fC9u_KEY.jsonl; a 48-token smoke first
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2
export E168_PLAN=$A/E-0194/C9.pt E190_LAM=32 PYTHONPATH=$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194c3 E191_CMP=$1
python3 -c "import json;J=json.load(open('specs/fC9_$2.json'));J['rows']=J['rows'][:8];[r.update(n_end=48) for r in J['rows']];json.dump(J,open('/tmp/s_$1_$2.json','w'))"
L=logs/f_f$1_$2; E93_MF=8 python -u $C/E-0191/code/cmp191.py --spec /tmp/s_$1_$2.json --out /tmp/s_$1_$2.jsonl > ${L}_s.log 2>&1 || { tail -n 15 ${L}_s.log | cut -c1-500; exit 1; }; echo smoke ok
E93_MF=100 python -u $C/E-0191/code/cmp191.py --spec specs/fC9_$2.json --out out/f/f$1_$2.jsonl > $L.log 2>&1 || { tail -n 15 $L.log | cut -c1-500; exit 1; }; grep "cmp191\]" $L.log | cut -c1-300; echo ok
