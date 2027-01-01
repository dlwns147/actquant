#!/bin/bash
# run408.sh TAG NAME.. (in the container of gs14vllm408.sh): ref408.py in the vLLM venv
set -u; A=/SSD/actquant_rloop; T=$1; shift; unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; L=$A/E-0191/logs/ref408_$T.log
$A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/ref408.py "$@" > $L 2>&1 || { tail -n 20 $L | cut -c1-400; exit 1; }; grep "ref408\]" $L
