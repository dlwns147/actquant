#!/bin/bash
# runm.sh <MK> <arm> <outdir> <runs> [extra args]: one cell group on the visible GPU with the right runner (hybrids: gsm95.py; dense: run95d.py).
source /SSD/actquant_rloop/work/rloop/experiments/E-0095/code/env.sh; cd $E95 || exit 1
export MK=$1 MPATH=${MP[$1]}; ARM=$2 OUT=$3 RUNS=$4; shift 4
case $MK in q35_*) python code/gsm95.py --arm $ARM --runs $RUNS --out $OUT "$@";; q3_*) python code/run95d.py --arm $ARM --runs $RUNS --out $OUT "$@";; esac
