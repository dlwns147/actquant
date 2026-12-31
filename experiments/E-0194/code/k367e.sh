#!/bin/bash
# k367e.sh SPEC (end-rule specs of arm B, fewer rows than 100): k367.sh with as many slots as rows (as k361e.sh)
n=$(python3 -c "import json;print(min(100,len(json.load(open('/SSD/actquant_rloop/E-0191/specs/$1.json'))['rows'])))") && RF_SLOTS=$n exec bash "$(dirname "$0")/k367.sh" "$1"
