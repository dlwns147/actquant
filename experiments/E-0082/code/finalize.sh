#!/bin/bash
set -e
source /SSD/actquant_rloop/work/rloop/experiments/E-0082/code/env.sh; cd $E82
python code/analyze.py results
echo "run ids: E-0082-calib E-0082-main $(date)" > results/finalize.done
