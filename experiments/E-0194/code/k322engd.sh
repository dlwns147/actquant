#!/bin/bash
# k322engd.sh SPEC (container, called like k322engc.sh): SPEC = eng322dt -> kernel, parity and speed test (eng322dt.py gpu); else eng322d.py SPEC = free generation of specs/SPEC.json
L=/SSD/actquant_rloop/E-0191/logs/$1.log; D=$(dirname $0); case $1 in eng322dt) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u $D/eng322dt.py gpu > $L 2>&1;; *) python3 -u $D/eng322d.py $1 >> $L 2>&1;; esac; grep -a "COMPILED\|PARITY\|SPEED\|eng322\|Error" $L | tail -n 90 | cut -c1-600; tail -n 1 $L | grep -q "DONE"
