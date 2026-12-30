#!/bin/bash
# k322engc.sh SPEC (container, called like k322r.sh): SPEC = eng322ct -> parity and speed test (eng322ct.py gpu); else eng322c.py SPEC = free generation of specs/SPEC.json
L=/SSD/actquant_rloop/E-0191/logs/$1.log; D=$(dirname $0); case $1 in eng322ct) python3 -u $D/eng322ct.py gpu > $L 2>&1;; *) python3 -u $D/eng322c.py $1 >> $L 2>&1;; esac; grep -a "COMPILED\|PARITY\|SPEED\|eng322\|Error" $L | tail -n 30 | cut -c1-600; tail -n 1 $L | grep -q "DONE"
