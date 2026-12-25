#!/bin/bash
# run194r74.sh PART...: step 74 a, reader: exact state (lin191 with zero law) on specs/t74r_PART.json -> E-0191/out/f/t74r_PART.jsonl
for p in "$@"; do bash /SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191u.sh t74r_$p:ZERO:HX1017 || exit 1; done
