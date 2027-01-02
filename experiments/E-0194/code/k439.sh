#!/bin/bash
# k439.sh SPEC.. (step 439) = k371c.sh with k439i.sh (= k371.sh, kivi439.py for kivi358.py): fresh 3- and 2-bit KV rows in the nested code (nest439.py). 100 slots as Oa, On
C=$(cd "$(dirname "$0")" && pwd); L=/SSD/actquant_rloop/E-0191/logs; export PYTHONPATH=$C/cut381${PYTHONPATH:+:$PYTHONPATH}
bash $C/k439i.sh "$@"; r=$?
for j in "$@"; do grep -q "^\[cut381\] end: changed \['cut365'\]; events [1-9]" $L/${j}_pk.log 2>/dev/null || { echo "$j FAIL: cut381 was not at work"; r=1; }
 grep -q "^\[nest439\] end: .*at 2 bit [1-9]" $L/${j}_pk.log 2>/dev/null || { echo "$j FAIL: nest439 was not at work"; r=1; }; done; exit $r
