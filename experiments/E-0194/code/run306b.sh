#!/bin/bash
# run268a.sh: arm A of step 268 (ref306.py) in the vLLM venv, on Slurm through kjob194.sh; environment of run194ref151b.sh
set -u; A=/SSD/actquant_rloop; unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; L=$A/E-0191/logs/ref306b_U$1.log
$A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/ref306b.py $1 > $L 2>&1 || { tail -n 20 $L | cut -c1-400; exit 1; }; grep "ref306\]" $L
