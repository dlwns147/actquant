#!/bin/bash
# run191a20.sh ARM: step 20, specs/py_ARM.json with its plan (EX: exact state, W5S engine)
set -e; A=/SSD/actquant_rloop; S=$A/work/rloop/experiments/E-0191/code; p=$1; [ $p = EX ] && p=W5S; bash $S/run191a18.sh py_$1 $p
