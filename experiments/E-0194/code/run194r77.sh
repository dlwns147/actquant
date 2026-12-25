#!/bin/bash
# run194r77.sh PART...: step 77 reader: exact state (lin191 with zero law) on specs/t77r_PART.json -> E-0191/out/f/t77r_PART.jsonl
for p in "$@"; do bash /SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191u.sh t77r_$p:ZERO:HX1017 || exit 1; done
