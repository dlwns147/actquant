#!/bin/bash
# run194ref151b.sh SHARD: smoke + one shard of ref151b.py (vLLM venv; paths and environment of run194ref140.sh)
set -u; A=/SSD/actquant_rloop; K=$(printf %02d $((10#$1))); unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; L=$A/E-0191/logs/ref151b_$K.log
$A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/ref151b.py $((10#$1)) > $L 2>&1 || { tail -n 20 $L | cut -c1-400; exit 1; }; grep "ref151b\]" $L
