#!/bin/bash
# run307j.sh NAME ROWS..: judge307.py on Slurm through kjob194.sh; rows and output in E-0194/b
set -u; A=/SSD/actquant_rloop; unset PYTHONPATH; export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_ref HF_HUB_OFFLINE=1; N=$1; shift; L=$A/E-0191/logs/judge307_$N.log; cd $A/E-0194/b
$A/venvs/vllm/bin/python $A/work/rloop/experiments/E-0194/code/judge307.py judge307_$N.json "$@" > $L 2>&1 || { tail -n 20 $L | cut -c1-400; exit 1; }; grep "judge307\]" $L
