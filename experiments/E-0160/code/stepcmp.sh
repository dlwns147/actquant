#!/bin/bash
X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160sc_$CUDA_VISIBLE_DEVICES PYTHONPATH=/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
mkdir -p $X/results
python -u $X/code/stepcmp.py ${MODDIR:-$R/code52} "$1" $X/results/$2.json
rc=$?; rm -rf /tmp/triton160sc_$CUDA_VISIBLE_DEVICES; exit $rc
