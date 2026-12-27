#!/bin/bash
# cpu159.sh glue | dry FILE..: inside ctr147.sh (tf5 image, CPU), settings of cpu158.sh; see cpu159.py
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $A/E-0191
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 E170_DM=1 E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:$PYTHONPATH E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=4 E194_COPY=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
rc=0; w=$1; shift; f() { grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime" | cut -c1-900; }
case $w in glue) J115_CHK=1 python -u $C/joint159.py cpu159 2>&1 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;;
 dry) for q in "$@"; do python -u $C/cpu159.py dry $q 2>&1 | tail -6 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1; done;; esac
[ $rc = 0 ] && echo "cpu159 $w PASS" || echo "cpu159 $w FAIL"; exit $rc
