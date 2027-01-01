#!/bin/bash
# k402.sh SPEC = k323engb.sh with eng402.py (Falcon-H1, exact state / KV by the spec's xstate, xkv); SPEC = test402 or test402_SLOTS: test402.py, log written anew, rc 0 only after a last line PASS
export TMPDIR=/dev/shm/aqrl_tmp TRITON_CACHE_DIR=/dev/shm/aqrl_tmp/triton TORCHINDUCTOR_CACHE_DIR=/dev/shm/aqrl_tmp/inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR
L=/SSD/actquant_rloop/E-0191/logs/$1.log; D=$(dirname $0); case $1 in test402*) a=${1#test402}; python3 -u $D/test402.py ${a#_} > $L 2>&1; k='^PASS$';; *) python3 -u $D/eng402.py $1 >> $L 2>&1; k=DONE;; esac
grep -a "KERNEL\|SAME\|PARITY\|STORES\|CALLS\|SPEED\|PASS\|FAIL\|failed\|eng32[23]\|Error" $L | tail -n 90 | cut -c1-1500; tail -n 1 $L | grep -q "$k"
