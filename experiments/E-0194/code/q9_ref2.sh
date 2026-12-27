#!/bin/bash
# q9_ref2.sh POOL SHARD: q9_ref2.py (vLLM venv; environment of run194ref151b.sh)
set -u; A=/SSD/actquant_rloop; unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; mkdir -p $A/E-0194/q9/logs; L=$A/E-0194/q9/logs/ref2_$1_$2.log
$A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/q9_ref2.py $1 $2 > $L 2>&1 || { tail -n 20 $L | cut -c1-400; exit 1; }; grep "q9ref2\]" $L
