#!/bin/bash
# run194ref140.sh SHARD: smoke + one shard of ref140.py (vLLM venv; paths and environment of run194ref130.sh)
set -u; A=/SSD/actquant_rloop; K=$(printf %02d $((10#$1))); unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; L=$A/E-0191/logs/ref140_$K.log
$A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/ref140.py $((10#$1)) > $L 2>&1 || { tail -n 20 $L | cut -c1-400; exit 1; }; grep "ref140\]" $L
