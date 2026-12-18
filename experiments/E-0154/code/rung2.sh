#!/bin/bash
# E-0154 HF worker (container aqrl_main, tf5 stack). usage: rung.sh <gpu> <log> <grad154 args...>
GPU=$1; LOG=$2; shift 2
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; cd /SSD/actquant_rloop/E-0154 || exit 1
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"
python3 -u code/${PYSCRIPT:-grad154.py} "$@"; rc=$?
e=$(date +%s); echo "EXIT $rc $e"; exit $rc
