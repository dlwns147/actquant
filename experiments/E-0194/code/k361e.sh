#!/bin/bash
# k361e.sh SPEC (end-rule specs, fewer rows than 100): k361.sh with as many slots as rows; with 100 slots for 7 rows the prompt programs are loaded for 100 before the refill driver takes 7 (r4680)
n=$(python3 -c "import json;print(min(100,len(json.load(open('/SSD/actquant_rloop/E-0191/specs/$1.json'))['rows'])))") && RF_SLOTS=$n exec bash "$(dirname "$0")/k361.sh" "$1"
