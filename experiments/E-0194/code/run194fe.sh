#!/bin/bash
# run194fe.sh HX HC: end-rule continuation of the two references on the never-used items (bfzE_ARM.json), codecs of run194fz.sh -> E-0194/b/bfzE_ARM.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; rc=0
export E168_PLAN=$A/E-0183/plans/HX1017.pt E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194fe
for a in "$@"; do S=specs/bfzE_$a.json; [ -f $S ] || continue; L=logs/bfzE_$a.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))"); case $a in HX) P=$C/E-0190/code/br190.py;; HC) P=$C/E-0191/code/cmp191.py; export E191_CMP=HX1017_u2;; *) exit 3;; esac
python -u $P --spec $S --out $A/E-0194/b/bfzE_$a.jsonl > $L 2>&1 && echo "$a ok" || { rc=1; tail -n 12 $L | cut -c1-400; }; done; exit $rc
