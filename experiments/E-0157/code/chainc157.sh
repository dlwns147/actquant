#!/bin/bash
# E-0157 p1 step 5: per-head live readout error C_w(h, w) with h157c.py (E-0154 h154 + per-head terms). usage: chainc157.sh <gpu> <stream ids...>
GPU=$1; shift; R=/SSD/actquant_rloop/E-0157
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $R || exit 1
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1
unset P68_NOKV; export CUDA_VISIBLE_DEVICES=$GPU
for K in "$@"; do
  while [ ! -e $R/out/g/gloc_s$K.pt ]; do python3 -c "import time;time.sleep(20)"; done; python3 -c "import time;time.sleep(5)"
  C="ref=/SSD/actquant_rloop/E-0118/plans/plan_ALL32f.pt,P138A=/SSD/actquant_rloop/E-0138/conv/plan_P138A.pt"; for w in 2 3 4 6 8; do C="$C,U$w=$R/data/plan_U$w.pt"; done
  echo START s$K $(date +%s); python3 -u $R/code/h157c.py --out $R/out/cw_s$K --stream $R/data/stream$K.pt --gloc $R/out/g/gloc_s$K.pt --cells "$C"; rc=$?; echo EXIT s$K $rc $(date +%s)
  [ $rc = 0 ] || exit $rc
done
