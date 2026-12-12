#!/bin/bash
# exec_17 arm chain on one GPU: run98v.py per arm, short200 + e90, cap 16384 (outputs $X17/prod). usage (inside job17.sh): bash $E98C/chain17.sh "R S5 K2S5 ..."
for A in $1; do
  echo "=== $A $(date -Is)"; python $E98C/run98v.py --arm $A --sets short200,e90 --cap 16384 --out $X17/prod --util ${UTIL:-0.88} > $X17/prod_$A.log 2>&1; echo "rc $? $A $(date -Is)"
  grep "run98v\] done" $X17/prod_$A.log
done
