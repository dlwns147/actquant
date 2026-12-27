#!/bin/bash
# k100_179.sh SPEC.. (through gs14b.sh GPU k100_179.sh SPEC): run179kf.sh's accuracy branch (packed KV store) in 100 slots, then its files under the plain name SPEC.jsonl*, where gs14b.sh, gr179a.sh and read179a.py look. Never replaces a file
O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0
for j in "$@"; do ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=100 bash "$(dirname "$0")/run179kf.sh" $j || { bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
