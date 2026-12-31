#!/bin/bash
# k368e.sh SPEC (end-rule specs of step 368's arms, fewer rows than 100): k368.sh with as many slots as rows (see k361e.sh)
n=$(python3 -c "import json;print(min(100,len(json.load(open('/SSD/actquant_rloop/E-0191/specs/$1.json'))['rows'])))") && RF_SLOTS=$n exec bash "$(dirname "$0")/k368.sh" "$1"
