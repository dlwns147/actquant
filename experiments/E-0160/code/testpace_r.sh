#!/bin/bash
X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160tp_$CUDA_VISIBLE_DEVICES PYTHONPATH=/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
for m in fp32 fp16 bf16; do python -u $X/code/testpace_r.py $m || exit 1; done; rm -rf /tmp/triton160tp_$CUDA_VISIBLE_DEVICES
