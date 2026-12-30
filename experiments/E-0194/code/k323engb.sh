#!/bin/bash
# k323engb.sh SPEC = k323eng.sh with compile caches and temporary files in /dev/shm (r4271 died of a full container root)
export TMPDIR=/dev/shm/aqrl_tmp TRITON_CACHE_DIR=/dev/shm/aqrl_tmp/triton TORCHINDUCTOR_CACHE_DIR=/dev/shm/aqrl_tmp/inductor; mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR; exec bash $(dirname $0)/k323eng.sh "$1"
