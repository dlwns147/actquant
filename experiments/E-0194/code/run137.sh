#!/bin/bash
# run137.sh smoke137*|all137*: step 137 (a), probe137.py run on one GPU -> E-0194/b/NAME.jsonl.npz (the name gs14b.sh brings back), log E-0191/logs/NAME.log. smoke = 2 scenes per gap (8 texts), all = 128 texts.
# A repeat needs a new name (smoke137b): gs14b.sh keeps files that are already here
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; O=$A/E-0194/b; mkdir -p $O $A/E-0191/logs; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; rc=0
for j in "$@"; do case $j in smoke137*) n=2;; all137*) n=1000;; *) echo "unknown $j"; exit 3;; esac; L=$A/E-0191/logs/$j.log
 python -u $C/probe137.py run $O/$j.jsonl.npz $n > $L 2>&1 && { grep "^check" $L; grep "^batch\|^ok" $L | tail -n 5 | cut -c1-300; echo "$j ok"; } || { tail -n 15 $L | cut -c1-500; echo "$j FAIL"; rc=1; }; done; exit $rc
