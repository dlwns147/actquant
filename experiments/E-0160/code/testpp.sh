#!/bin/bash
X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160pp_$CUDA_VISIBLE_DEVICES PYTHONPATH=/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
python -u $X/code/testpp.py; rc=$?; rm -rf /tmp/triton160pp_$CUDA_VISIBLE_DEVICES; exit $rc
