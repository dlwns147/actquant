#!/bin/bash
# run207lw.sh s207l8|s207l6|s207l4|s207l3|s207l2 (gs14b.sh): law207.py for one width a card (one card for all five would take about 2 h)
A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; export PYTHONDONTWRITEBYTECODE=1 L207_W=${1#s207l}
python -u $C/law207w.py $A/E-0194/b/$1.jsonl.npz 2>&1 | grep -v "FutureWarning\|DeprecationWarning" | tee $A/E-0191/logs/$1.log; exit ${PIPESTATUS[0]}
