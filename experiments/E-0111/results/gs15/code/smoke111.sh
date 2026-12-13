#!/bin/bash
# E-0111 smoke: the production path (run111 production settings, reservation thresholds) on the 2 SHORTEST eligible MATH items (k 0) and the
# 2 shortest RULER-8K items of each task per arm, then score111 (tf5 env) -> $X111/smoke/per_unit.jsonl.
cd $X111
for arm in K3S5 K2 PK LS LSP; do
  python $E111C/run111.py --arm $arm --contest math --sets math --k 0 --n 2 --short-first --out $X111/smoke > $X111/logs/smoke_${arm}.log 2>&1; echo "SMOKE $arm math rc $?"
  python $E111C/run111.py --arm $arm --contest ruler_8k --n 2 --short-first --out $X111/smoke --max-seqs 8 > $X111/logs/smoke_${arm}_r8.log 2>&1; echo "SMOKE $arm ruler_8k rc $?"
done
