#!/bin/bash
# c372b.sh NAME = c372.sh with the unit part alone (t371u.sh) for t371b; was c372.sh NAME (container; gs14d.sh GPU c372.sh t371 q179kr1Op q179kr6Op): t371* = the parity test of arm O plain; a spec runs only when the test's log ends in PASS
C=$(cd "$(dirname "$0")" && pwd); L=/SSD/actquant_rloop/E-0191/logs
case $1 in t371*) exec bash $C/t371u.sh $1;; esac
tail -qn 1 $L/t371*.log 2>/dev/null | grep -q "^t371[a-z]* PASS$" || { echo "c372: no parity PASS, $1 not run"; exit 3; }
exec bash $C/k371.sh $1
