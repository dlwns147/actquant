#!/bin/bash
# E-0128 p34 final analysis (CPU, gs15): waits for all p34 jobs, writes p34/step2.md (JSD, strides 128 + 1), p34/step4.md (accuracy). Polls up to 15 h.
X=/SSD/actquant_rloop/E-0128; cd $X; source code/env128g.sh
JOBS="jsd128 jsd1_D82 jsd1_DG82 jsd1_DW82 jsd1_JG72 jsd1_JW72 post accDW16 accDW16r"
for i in $(seq 1 900); do ok=1; for J in $JOBS; do [ -e p34/done/$J ] || ok=0; done; [ $ok = 1 ] && break; sleep 60; done
[ $ok = 1 ] || { echo "timeout" > p34/fin.status; exit 1; }
python3 code/ana_p34_s2.py p34/jsd p34/step2.md > logs/p34fin.log 2>&1
python3 code/ana_p34_acc.py /SSD/actquant_rloop/E-0132/acc12 p34/step4.md >> logs/p34fin.log 2>&1
echo done > p34/fin.status
