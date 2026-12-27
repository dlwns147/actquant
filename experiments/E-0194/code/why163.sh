#!/bin/bash
# why163.sh why163: body for gs14b.sh, one GPU, below 5 min: why163.py cuda in the environment of 'run163.sh unit' -> 'why163 PASS' / 'FAIL', log E-0191/logs/why163.log
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p logs; nvidia-smi -L | head -1
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC
export E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=10 TRITON_CACHE_DIR=/tmp/triton_163why_${CUDA_VISIBLE_DEVICES:-0}
python -u $C/why163.py cuda 2>&1 | grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning" | cut -c1-1200 | tee logs/why163.log; tail -n 1 logs/why163.log | grep -q "^why163 PASS" || { echo "why163 FAIL"; exit 1; }
