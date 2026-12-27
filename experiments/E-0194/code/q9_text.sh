#!/bin/bash
# q9_text.sh: q9_text.py (vLLM venv; environment of q9_ref.sh)
set -u; A=/SSD/actquant_rloop; unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_txt HF_HUB_OFFLINE=1; mkdir -p $A/E-0194/q9/logs; L=$A/E-0194/q9/logs/text.log
$A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/q9_text.py > $L 2>&1 || { tail -n 20 $L | cut -c1-400; exit 1; }; grep "q9text\]" $L
