#!/bin/bash
# steprec.sh <module dir> <out name> <steps> <layers>
X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160sr_$CUDA_VISIBLE_DEVICES PYTHONPATH=/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
python -u $X/code/steprec.py "$1" $X/states $X/results/$2.json $3 $4
rc=$?; rm -rf /tmp/triton160sr_$CUDA_VISIBLE_DEVICES; exit $rc
