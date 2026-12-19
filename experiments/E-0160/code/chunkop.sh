#!/bin/bash
source /SSD/actquant_rloop/E-0128/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160co_$CUDA_VISIBLE_DEVICES
python -u /SSD/actquant_rloop/E-0160/code/chunkop.py; rc=$?; rm -rf /tmp/triton160co_$CUDA_VISIBLE_DEVICES; exit $rc
