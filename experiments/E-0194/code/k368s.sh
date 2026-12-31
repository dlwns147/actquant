#!/bin/bash
# k368s.sh NAME (container, through gs14c.sh GPU k368s.sh NAME): sens368s = 4 windows, sens368 = 512; output E-0194/b/NAME.jsonl (json) and .npz, log E-0191/logs/NAME.log, both brought back
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; export PYTHONDONTWRITEBYTECODE=1
case $1 in sens368s) n=4;; sens368) n=512;; sens368b) n=512;; *) exit 2;; esac; [ -e $O/$1.jsonl ] && { echo "$1 is on file: not run"; exit 1; }
python3 -u $C/sens368.py $O/$1.jsonl $n > $L/$1.log 2>&1; r=$?; grep "^\[sens368\]" $L/$1.log | tail -n 6; [ $r = 0 ] || tail -n 15 $L/$1.log; exit $r
