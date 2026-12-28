#!/bin/bash
# run207l.sh s207lx | s207l (through gs14b.sh GPU run207l.sh s207l): law207.py, the write-correction constants of arm V; x = smoke (24 heads, 40 writes, writes no constants). Whole run: V207_cmp.npz in E-0191/out/coef, a copy comes back as E-0194/b/s207l.jsonl.V207_cmp.npz
A=/SSD/actquant_rloop; C=$(cd "$(dirname "$0")" && pwd); case $1 in s207lx) o="24 40";; s207l) o=;; *) exit 2;; esac; export PYTHONDONTWRITEBYTECODE=1
python -u $C/law207.py $A/E-0194/b/$1.jsonl.npz $o 2>&1 | grep -v "FutureWarning\|DeprecationWarning" | tee $A/E-0191/logs/$1.log; r=${PIPESTATUS[0]}; [ $r = 0 ] && [ $1 = s207l ] && cp $A/E-0191/out/coef/V207_cmp.npz $A/E-0194/b/s207l.jsonl.V207_cmp.npz; exit $r
