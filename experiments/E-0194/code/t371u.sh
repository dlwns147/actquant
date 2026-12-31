#!/bin/bash
# t371u.sh NAME (container; gs14d.sh GPU t371u.sh t371b): the unit part of t371.sh alone, about 2 minutes, after its test371.py was repaired (index tables of freed layouts). The part with the model is not run again: it must be on record as passed in logs/t371.log ('test371 cmp PASS')
#  logs/NAME.log ends in 'NAME PASS' or 'NAME FAIL'; NAME = t371 + small letters (the gate c372.sh reads these), never one that is there
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; L=$A/E-0191/logs; export PYTHONDONTWRITEBYTECODE=1; mkdir -p /tmp/triton_all
n=$1; [[ $n =~ ^t371[a-z]+$ ]] || { echo "t371u.sh: NAME = t371 and small letters"; exit 2; }; [ -e $L/$n.log ] && { echo "$L/$n.log is there: take another name"; exit 2; }; bad=0
{ c=$(grep "^test371 cmp " $L/t371.log | tail -n 1); echo "[t371u] on record in t371.log: ${c:-nothing}"
  ( export E371_PLAIN=1 E190_LAM=0 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test371.py unit 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" ); } 2>&1 | tee $L/$n.log | cut -c1-1500
grep -q "^\[t371u\] on record in t371.log: test371 cmp PASS$" $L/$n.log || bad=1; grep -q "^test371 unit PASS$" $L/$n.log || bad=1
[ $bad = 0 ] && echo "$n PASS" | tee -a $L/$n.log || echo "$n FAIL" | tee -a $L/$n.log; exit $bad
