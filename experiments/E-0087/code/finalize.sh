#!/bin/bash
# tables and labels from the raw rows (also partial ones); results/finalize.done only when every cell is complete. Exit 4 = a cell is short.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0087; source code/env_dense.sh
python code/finalize87.py $RAW results > results/finalize.log 2>&1; rc=$?
[ $rc = 0 ] || { echo "finalize87 rc $rc (see results/finalize.log)"; exit $rc; }
{ echo "finalized $(date -Is)"; echo E-0087-full-hybrid; echo E-0087-full-dense; } > results/finalize.done
