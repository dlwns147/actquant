#!/bin/bash
# runvfa320.sh NAME.. (Slurm through kjob194.sh): vfa320.py in the vLLM venv, one NAME after another; environment of run309.sh
set -u; A=/SSD/actquant_rloop; unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1
for n in "$@"; do L=$A/E-0191/logs/vfa320_$n.log; $A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/vfa320.py $n > $L 2>&1 || { tail -n 20 $L | cut -c1-400; exit 1; }; grep "vfa320\]" $L; done
