#!/bin/bash
# g367.sh TAG (container, through gs14c.sh GPU g367.sh TAG; step 367): g367_smoke = 2 windows, 2 cells with the self-tests | g367_0, g367_1, g367_2 = a seed's 20 windows, all 24 cells (run367b.sh)
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; exec > >(tee $A/E-0191/logs/$1.log) 2>&1; export TMPDIR=/dev/shm/aqrl_tmp TRITON_CACHE_DIR=/dev/shm/aqrl_tmp/triton_$1; mkdir -p $TMPDIR
case $1 in g367_smoke*) bash $C/run367b.sh 0 --n-docs 2 --batch-size 2 --cells 16:16,2:2 --out $A/E-0194/b/$1.jsonl;; g367_[012]) bash $C/run367b.sh ${1#g367_};; *) echo "unknown $1"; false;; esac; r=$?
rm -rf /dev/shm/aqrl_tmp/triton_$1; sleep 1; exit $r
