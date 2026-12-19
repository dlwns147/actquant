#!/bin/bash
X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128; E=/SSD/actquant_rloop/E-0156
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160cap_$CUDA_VISIBLE_DEVICES PYTHONPATH=$X/code/cap:$R/code52:/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E160_CAP=$X/states
python -u $X/code/cap/run131.py --kv K3 --state STEP579 --s32 $E/planfiles/plan_STEP579.pt --state-bytes 9108064 --mb 0 --res $R/code125/reservation.json --items $E/items/math_smoke.json --k 0 --cap 64 --max-seqs 128 --util 0.5 --out $X/cap_out --tag cap
rc=$?; rm -rf /tmp/triton160cap_$CUDA_VISIBLE_DEVICES; exit $rc
