#!/bin/bash
# in the container: run198g.sh E_H3 E_H4 : grade   end-rule batches (if their spec exists), then grading of H3 and H4
D=$(dirname "$0"); W=/SSD/actquant_rloop/E-0198; for j in E_H3 E_H4; do [ -f $W/specs/$j.json ] || continue; bash $D/run198h.sh $j || exit 1; done
cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh; python3 $D/grade198h.py H3 H4
