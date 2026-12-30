#!/bin/bash
# k322prof.sh ENGINE SPEC ROWS TOKENS TAG (container): prof322.py
L=/SSD/actquant_rloop/E-0191/logs/prof322_$5.log; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u $(dirname $0)/prof322.py $1 $2 $3 $4 > $L 2>&1; grep "\[prof\]" $L; grep -q "prof\] DONE" $L
