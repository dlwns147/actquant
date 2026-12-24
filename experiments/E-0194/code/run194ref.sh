#!/bin/bash
# run194ref.sh w16|w4: 8-row smoke, then the 200 prompts (ref17.py, vLLM venv) -> E-0191/out/f/ref_W_{0,1.5}.jsonl
set -u; A=/SSD/actquant_rloop; unset PYTHONPATH TRITON_CACHE_DIR; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; P=$A/venvs/vllm/bin/python; S=$A/work/rloop/experiments/E-0194/code/ref17.py; L=$A/E-0191/logs/ref_$1
$P $S $1 /tmp/s_$1 8 > ${L}_s.log 2>&1 || { tail -n 20 ${L}_s.log | cut -c1-400; exit 1; }; echo smoke ok; $P $S $1 $A/E-0191/out/f/ref_$1 > $L.log 2>&1 || { tail -n 20 $L.log | cut -c1-400; exit 1; }; grep "ref17\]" $L.log
