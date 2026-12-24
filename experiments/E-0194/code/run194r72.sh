#!/bin/bash
# run194r72.sh PART...: step 72 reader: exact state (lin191 with zero law) on specs/t72r_PART.json -> E-0191/out/f/t72r_PART.jsonl
for p in "$@"; do bash /SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191u.sh t72r_$p:ZERO:HX1017 || exit 1; done
