#!/bin/bash
# run203.sh s203x|s203A|s203B (gs14b.sh): step 200, proj203.py on one recorded text; x = smoke (24 heads, 80 writes)
A=/SSD/actquant_rloop; C=$(cd "$(dirname "$0")" && pwd); case $1 in s203A) r=rec_d2001S_R0; o=;; s203B) r=rec_d2006S_R0; o=;; s203x) r=rec_d2001S_R0; o="24 80";; *) exit 2;; esac
python -u $C/proj203.py $A/E-0194/rec200/rec_cal_01.jsonl.$r.pt $A/E-0194/b/$1.jsonl.npz $o 2>&1 | tee $A/E-0191/logs/$1.log; exit ${PIPESTATUS[0]}
