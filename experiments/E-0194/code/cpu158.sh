#!/bin/bash
# cpu158.sh [wid] [ledger] [kern] [compile] [dry] [glue]: inside ctr147.sh (tf5 image, CPU): tests of step 158, see cpu158.py
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $A/E-0191
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 E170_DM=1 E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:$PYTHONPATH E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=8 E194_COPY=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
rc=0; w=" ${*:-ledger kern compile dry glue} "; f() { grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime" | cut -c1-900; }
case "$w" in *" wid "*) python -u $C/cpu158.py wid 2>&1 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;; esac
case "$w" in *" spec "*) python3 $C/mk158.py spec 2>&1 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;; esac
case "$w" in *" ledger "*) python3 $C/mk158.py ledger 2>&1 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;; esac
case "$w" in *" kern "*) E93_MF=4 python -u $C/cpu158.py kern 2>&1 | tail -25 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;; esac
case "$w" in *" compile "*) TRITON_CACHE_DIR=/tmp/tc python -u $C/cpu158.py compile 2>&1 | tail -25 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;; esac
case "$w" in *" dry "*) for q in s158 s158o; do python -u $C/cpu158.py dry $q 2>&1 | tail -6 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1; done;; esac
case "$w" in *" glue "*) J157_CRC=1 J115_CHK=1 python -u $C/joint158.py cpu158 2>&1 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;; esac
[ $rc = 0 ] && echo "cpu158 $w PASS" || echo "cpu158 $w FAIL"; exit $rc
