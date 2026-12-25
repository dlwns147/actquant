#!/bin/bash
# run194r87x.sh PART...: step 87 reader, corrected (exact from token 1, partner p39): exact state (lin191 with zero law) on specs/t87x_PART.json -> E-0191/out/f/t87x_PART.jsonl
for p in "$@"; do bash /SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191u.sh t87x_$p:ZERO:HX1017 || exit 1; done
