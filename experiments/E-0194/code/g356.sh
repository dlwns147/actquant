#!/bin/bash
# g356.sh TAG (container, through gs14c.sh GPU g356.sh TAG; step 356): g356_smoke = 2 windows, 2 cells with the self-tests | g356_0, g356_1, g356_2 = a seed's 20 windows, all 24 cells (run356.sh)
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; exec > >(tee $A/E-0191/logs/$1.log) 2>&1; export TMPDIR=/dev/shm/aqrl_tmp TRITON_CACHE_DIR=/dev/shm/aqrl_tmp/triton_$1; mkdir -p $TMPDIR
case $1 in g356_smoke*) bash $C/run356.sh 0 --n-docs 2 --batch-size 2 --cells 16:16,2:2 --out $A/E-0194/b/$1.jsonl;; g356_[012]) bash $C/run356.sh ${1#g356_};; *) echo "unknown $1"; false;; esac; r=$?
rm -rf /dev/shm/aqrl_tmp/triton_$1; sleep 1; exit $r
