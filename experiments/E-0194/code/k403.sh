#!/bin/bash
# k403.sh SPEC = k323engb.sh with eng403.py (Falcon-H1, stochastic rounding of the state codes by the spec's sr)
export TMPDIR=/dev/shm/aqrl_tmp TRITON_CACHE_DIR=/dev/shm/aqrl_tmp/triton TORCHINDUCTOR_CACHE_DIR=/dev/shm/aqrl_tmp/inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR
L=/SSD/actquant_rloop/E-0191/logs/$1.log; python3 -u $(dirname $0)/eng403.py $1 >> $L 2>&1
grep -a "eng323\|eng403\|Error" $L | tail -n 20 | cut -c1-600; tail -n 1 $L | grep -q DONE
