#!/bin/bash
# run194ref82.sh: 8-row smoke, then ref82.py (vLLM venv)
set -u; A=/SSD/actquant_rloop; unset PYTHONPATH TRITON_CACHE_DIR; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; P=$A/venvs/vllm/bin/python; S=$A/work/rloop/experiments/E-0194/code/ref82.py; L=$A/E-0191/logs/ref82
$P $S smoke > ${L}_s.log 2>&1 || { tail -n 20 ${L}_s.log | cut -c1-400; exit 1; }; grep "ref82\]" ${L}_s.log; $P $S > $L.log 2>&1 || { tail -n 20 $L.log | cut -c1-400; exit 1; }; grep "ref82\]" $L.log
