#!/bin/bash
# pace.sh <tag> <items file name (math_smoke|zebra_smoke)> <cap> ; env: E160_CHUNK, PACE_CHECK, PACE_OFF  (GPU via CUDA_VISIBLE_DEVICES from job.sh)
X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128; E=/SSD/actquant_rloop/E-0156
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160pa_$CUDA_VISIBLE_DEVICES PYTHONPATH=$X/code/pace:$R/code52:/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH
export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
python -u $X/code/pace/run131r.py --kv K3 --state PACE48 --state-bytes 10125312 --mb 0 --res $R/code125/reservation.json --items $E/items/$2.json --k 0 --cap $3 --max-seqs 128 --util 0.5 --out $X/pace_out --tag $1 ${PACE_N:+--n $PACE_N}
rc=$?; rm -rf /tmp/triton160pa_$CUDA_VISIBLE_DEVICES; exit $rc
