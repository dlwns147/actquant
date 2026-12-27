#!/bin/bash
# cpu161.sh glue | wid | dry [--tap] FILE..: CPU container, settings of cpu158.sh with plan A2 and constants U8a / A2; see cpu161.py
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 E170_DM=1 E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:$PYTHONPATH E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8a E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 E194_COPY=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
rc=0; w=$1; shift; t=; [ "${1:-}" = --tap ] && { t=--tap; shift; }; f() { grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime" | cut -c1-900; }
case $w in glue) J157_CRC=1 J115_CHK=1 python -u $C/joint161.py --tap cpu161 2>&1 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;; wid) python $C/cpu161.py wid || rc=1;;
 dry) for q in "$@"; do python -u $C/cpu161.py dry $q $t 2>&1 | tail -6 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1; done;; esac
[ $rc = 0 ] && echo "cpu161 $w PASS" || echo "cpu161 $w FAIL"; exit $rc
