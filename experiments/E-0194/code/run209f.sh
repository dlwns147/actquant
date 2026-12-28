#!/bin/bash
# run209.sh s209d0|s209d1 (gs14b.sh): step 209, law of one write of every head at 2 bit as deployed, 48 texts x 2,048 tokens (spec sp_HX1017 with plan U2, as run194m.sh), dither off (d0) | on (d1, must repeat law/U2)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; P=$C/E-0191/code; cd $A/E-0191; case $1 in s209f0) export E170_DM=0 E184_QDEC=0;; s209d1) export E170_DM=1;; *) exit 2;; esac
export E190_LAM=32 PYTHONPATH=$C/E-0190/code:$P:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_209 E168_PLAN=$A/E-0194/U2.pt E93_MF=48 E191_CMP=ZERO
python -u $C/E-0194/code/nod209f.py --spec $A/E-0194/b/sp209.json --out $A/E-0194/b/$1.jsonl > $A/E-0191/logs/$1.log 2>&1; r=$?; tail -n 12 $A/E-0191/logs/$1.log | cut -c1-500; exit $r
