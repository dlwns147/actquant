# cpu159b.sh: body for gs14cpu.sh ('source $C/cpu159b.sh kern | dry | glue'): environment of the engine for the CPU tests of step 159 B
export E170_DM=1 E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=8 E194_COPY=0 MKL_NUM_THREADS=8
f() { grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime\|^\[sw194\]" | cut -c1-900; }
case $1 in
 kern) E93_MF=4 python -u $C/cpu159b.py kern 2>&1 | f;;
 dry) python -u $C/cpu159b.py dry s159b 2>&1 | tail -6 | f;;
 glue) mkdir -p /tmp/g159b; C159_KEEP=/tmp/g159b J157_CRC=1 J115_CHK=1 python -u $C/joint159b.py cpu159b 2>&1 | f;;
esac; exit ${PIPESTATUS[0]}
