#!/bin/bash
# k440.sh SPEC.. (step 440) = k355.sh with kivi440.py for kivi355.py (k440i.sh): PM-KVQ forms with fresh 3- and 2-bit KV rows in the narrowed rows' code (nest439b.py); a run whose log does not show it at work fails
C=$(cd "$(dirname "$0")" && pwd); bash $C/k440i.sh "$@"; r=$?
for j in "$@"; do grep -q "^\[nest439\] end: .*at 2 bit [1-9]" /SSD/actquant_rloop/E-0191/logs/${j}_pk.log 2>/dev/null || { echo "$j FAIL: nest439 was not at work"; r=1; }; done; exit $r
