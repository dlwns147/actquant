#!/bin/bash
# pacek.sh <tag> <chunk 0|1>: PACE-r with rounding OFF on zebra_smoke, 1 item, cap 1024 (compare with the fp32 arm of thr.sh on the same item)
X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128; E=/SSD/actquant_rloop/E-0156
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160pk_$CUDA_VISIBLE_DEVICES PYTHONPATH=$X/code/pace:$R/code52:/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH PACE_OFF=1 PACE_N=1
export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
[ "$2" = 1 ] && export E160_CHUNK=256
python -u $X/code/pace/run131r.py --kv K3 --state PACE48 --state-bytes 10125312 --mb 0 --res $R/code125/reservation.json --items $E/items/zebra_smoke.json --k 0 --cap 1024 --max-seqs 128 --util 0.85 --out $X/pace_out --tag $1 --n 1
rc=$?; rm -rf /tmp/triton160pk_$CUDA_VISIBLE_DEVICES; exit $rc
