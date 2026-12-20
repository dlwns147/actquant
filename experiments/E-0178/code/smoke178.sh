#!/bin/bash
# E-0178 B1 smoke (after cap178 of trace 0 with --val --dump-w): replay layers 0 and 12 for 2,048 writes with the oracle self-test, timing and quad/nearest ratio inputs.
R=/SSD/actquant_rloop/E-0178; source /SSD/actquant_rloop/E-0128/code/env128g.sh; export TRITON_CACHE_DIR=$R/triton_rep PYTHONPATH=/SSD/actquant_rloop/E-0163/code:$PYTHONPATH TRITON_F32_DEFAULT=ieee
[ -f $R/cap/WT_norm.pt ] && cp $R/cap/WT_norm.pt $R/WT_norm.pt
mkdir -p $R/out/smoke
python3 -I -u $R/code/rep178.py --layers 0,12 --traces 0 --capdir $R/cap --out $R/out/smoke --wtn $R/WT_norm.pt --rtn2 --selftest --smoke --steps 2048 --val $R/cap/t0_val.pt || exit 1
for j in 0 12; do python3 -I -u $R/code/selftest178.py $R/cap $R/out/smoke $j 0 || exit 2; done
