#!/bin/bash
# run194z.sh ARM X: step 45, exact state + law ARM (a only) on specs/p45_ARM_X.json -> out/f and a copy in E-0194/b for score29.py
set -u; n=p45_$1_$2; A=/SSD/actquant_rloop; bash $A/work/rloop/experiments/E-0191/code/run191u.sh $n:$1:HX1017 || exit 1; cp $A/E-0191/out/f/$n.jsonl $A/E-0191/out/f/$n.jsonl.info.json $A/E-0194/b/ && echo "$n copied"
