#!/bin/bash
# k380.sh SPEC (container aqrl_e187, through gs14d.sh GPU k380.sh SPEC ..): price380.py price SPEC -> E-0194/b/SPEC.jsonl.price.npz, log E-0191/logs/SPEC.log
L=/SSD/actquant_rloop/E-0191/logs/$1.log; [ -e $L ] && { echo "$L is on file: not run"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KEEP=${KEEP:-26} LAY=${LAY:-4}; python3 -u $(dirname $0)/price380.py price $1 > $L 2>&1; tail -n 40 $L | cut -c1-900; grep -q "price380\] DONE" $L
