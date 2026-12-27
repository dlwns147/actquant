#!/bin/bash
# cpu175.sh glue | fault | dry FILE..: CPU, in the container; settings of cpu158.sh; see cpu175.py
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $X/E-0098 && source code/env.sh > /dev/null; cd $A/E-0187 && source code/env187.sh > /dev/null; cd $A/E-0191
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 E170_DM=1 E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:$PYTHONPATH E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=8 E194_COPY=0 J157_CRC=1 J115_CHK=1
rc=0; w=$1; shift; f() { grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime" | cut -c1-1200; }
case $w in glue) export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; python -u $C/joint175.py cpu175 2>&1 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1;;
 fault) export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; for q in ring kept shadow; do (FAULT=$q python -u $C/joint175.py cpu175 > /tmp/f175_$q.log 2>&1 && echo "fault $q NOT SEEN" || { grep "^\[j107\].*FAIL" /tmp/f175_$q.log | grep -q "recent KV" && echo "fault $q seen: $(grep '^\[j107\].*FAIL' /tmp/f175_$q.log | cut -c1-300)" || { echo "fault $q: another end"; tail -5 /tmp/f175_$q.log; }; }) & done; wait;;
 dry) export OMP_NUM_THREADS=8; for q in "$@"; do python -u $C/cpu175.py dry $q 2>&1 | tail -6 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1; done;; esac
echo "cpu175 $w rc $rc"; exit $rc
