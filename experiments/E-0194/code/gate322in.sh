#!/bin/bash
# gate322in.sh NAME DIR [N] (in the container): gate322.py with runvfa320.sh's environment
set -u; A=/SSD/actquant_rloop; unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; L=$A/E-0191/logs/$1${3:+_smoke}.log
$A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/gate322.py "$@" > $L 2>&1 || { tail -n 30 $L | cut -c1-500; exit 1; }; grep -A8 "gate322\]" $L | cut -c1-600
