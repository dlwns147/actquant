#!/bin/bash
# E-0178 p5 debug: locate the failing index (CUDA_LAUNCH_BLOCKING=1), trace 0, short T
R=/SSD/actquant_rloop/E-0178; source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $R
export CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$R/code/shadow:/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1
export TRITON_CACHE_DIR=$R/triton_cap; unset P68_NOKV; mkdir -p $R/capdbg $R/out
python3 -u $R/code/cap178.py --out $R/out/dbg1 --stream $R/streams/stream0.pt --capdir $R/capdbg --tag dbg --T ${DT:-608} --val --dump-w
