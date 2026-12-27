# cpu159m.sh: body for gs14cpu.sh ('source $C/cpu159m.sh glue | dry SPEC.. | dryf SPEC..'): environment of the engine for the CPU tests of step 159 M; dryf = fork specs on joint159b.py
export E170_DM=1 E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=4 E194_COPY=0 MKL_NUM_THREADS=8
f() { grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime\|^\[sw194\]" | cut -c1-900; }; w=$1; shift; rc=0
case $w in glue) J115_CHK=1 python -u $C/joint159m.py cpu159m 2>&1 | f; rc=${PIPESTATUS[0]};;
 dry) for q in "$@"; do python -u $C/cpu159m.py dry $q 2>&1 | tail -4 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1; done;;
 dryf) for q in "$@"; do python -u $C/cpu159b.py dry $q 2>&1 | tail -4 | f; [ ${PIPESTATUS[0]} = 0 ] || rc=1; done;; esac; exit $rc
