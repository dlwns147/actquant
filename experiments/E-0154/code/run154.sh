#!/bin/bash
# E-0154 worker (container aqrl_main). usage: run154.sh <gpu> <outdir> <logfile> <h154 args...>
GPU=$1; OUT=$2; LOG=$3; shift 3
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0154 || exit 1
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1
unset P68_NOKV; export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p $OUT
s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"
python3 -u /SSD/actquant_rloop/E-0154/code/${H154SCRIPT:-h154.py} --out $OUT "$@"; rc=$?
e=$(date +%s); echo "EXIT $rc $e"; exit $rc
