#!/bin/bash
# run194b91e.sh PART...: step 91, exact state under the deadline: specs/d91_E_PART.json -> E-0191/out/f/d91_E_PART.jsonl
for p in "$@"; do bash /SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191u.sh d91_E_$p:ZERO:HX1017 || exit 1; done
