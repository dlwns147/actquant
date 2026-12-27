#!/bin/bash
# run178.sh s178{f,g,v}{6,4,3,2}: step 178 law runs; run177.sh with other names
#  s177lRv = the reference A2F (plan A2, constants A2, loss A2F; law149.py). The others = plan W177, whose loss comes with its constants (law159b.py). They exist only when con177.py const did not stop
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 E191_EVERY=8; unset E194_PLANB E194_CMPB
for j in "$@"; do case $j in s177lRv) D=law149.py;; s178[fgv][6432]) D=law159b.py;; *) echo "$j unknown"; rc=3; continue;; esac
 o=$O/$j.jsonl; [ $o.gain.npz -nt specs/$j.json ] && grep -q "^$j complete" logs/$j.log && { echo "$j complete, kept"; continue; }
 p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'])")) || { echo "$j FAIL: no spec"; rc=1; continue; }
 export E168_PLAN=$A/E-0194/${p[1]}.pt E93_MF=${p[0]} E191_CMP=${p[2]} TRITON_CACHE_DIR=/tmp/triton_178l_${p[1]}_${CUDA_VISIBLE_DEVICES:-0}
 python -u $C/$D --spec specs/$j.json --out $o > logs/$j.log 2>&1 && { grep "^\[law149\]\|^\[brn11\]\|br185\] done" logs/$j.log | cut -c1-900; echo "$j complete" >> logs/$j.log; echo "$j ok"; } || { tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; rc=1; }; done; exit $rc
