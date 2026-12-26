#!/bin/bash
# run136.sh smoke*|all*: step 136, probe136.py run on one GPU -> E-0194/b/NAME.jsonl.npz (the name gs14b.sh brings back), log E-0191/logs/NAME.log. smoke = 2 scenes per gap (16 texts, 96 rows; the long batch has its full size, so its time and peak memory are those of the full run), all = every scene.
# A repeat needs a new name (smoke2, all2): gs14b.sh keeps files that are already here. BT = largest rows x tokens in a batch (default 90,000)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; O=$A/E-0194/b; mkdir -p $O $A/E-0191/logs; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; rc=0
for j in "$@"; do case $j in smoke*) n=2;; all*) n=1000;; *) echo "unknown $j"; exit 3;; esac; L=$A/E-0191/logs/$j.log
 python -u $C/probe136.py run $O/$j.jsonl.npz $n > $L 2>&1 && { grep "^batch\|^against\|^ok" $L | tail -n 6 | cut -c1-300; echo "$j ok"; } || { tail -n 15 $L | cut -c1-500; echo "$j FAIL"; rc=1; }; done; exit $rc
