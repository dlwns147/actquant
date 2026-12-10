#!/bin/bash
# E-0093 step 9 lane on an assigned GPU (G_ASSIGNED): accept93s for the given cfgs, then (optional) bench93s. cwd = tf5 tree.
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; O=$E93/results/s9; export CUDA_VISIBLE_DEVICES=$G_ASSIGNED; rc=0
for c in $CFGS; do timeout 3000 python -u $E93/code/accept93s.py --cfg $c --Bs 1,8,24,128 --out $O || rc=1; echo "lane93s: accept $c rc $rc $(date -Is)"; done
if [ -n "$BENCH" ]; then timeout 3000 python -u $E93/code/bench93s.py --cells $BENCH --Bs 24,64,128 --ctx 1024,8192,16384 --prof 1 --out $O/${BOUT:-bench93s.json} || rc=1; echo "lane93s: bench rc $rc"; fi
exit $rc
