#!/bin/bash
# test194c.sh [law] [codec]: GPU equality check of lin194.py and compact194.py (test194c.py), one process, 16 slots, 8 rows, 160 tokens; runs not started after 330 s are skipped and named: a first launch compiles, so give law and codec one job each (compiled kernels are kept in E-0191/cache194c_*). Launch as run191u.sh (sjobcmd194.sh NAME "bash .../test194c.sh")
set -u; cd /SSD/actquant_rloop/E-0191; [ "$E170_DM" = 1 ] || exit 2; C=/SSD/actquant_rloop/work/rloop/experiments
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E190_LAM=32 PYTHONPATH=$C/E-0194/code:$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0191/cache194c_${1:-all}/triton E126_EXTDIR=/SSD/actquant_rloop/E-0191/cache194c_${1:-all}/ext E194_TEST_S=${E194_TEST_S:-330}
L=logs/test194c_${1:-all}_$(date +%m%d_%H%M%S).log; python -u $C/E-0194/code/test194c.py gpu "$@" > $L 2>&1; rc=$?
sed -n '/RESULTS/,$p' $L | cut -c1-600; grep "SKIPPED\|\[compact194\]" $L | cut -c1-250; [ $rc = 0 ] || tail -n 15 $L | cut -c1-600; echo "log E-0191/$L, exit $rc"; exit $rc
