#!/bin/bash
# run194t70rs.sh PART...: step 70 arm RS, PART = 0..3: mix70t.py with random signs (seed 1, every write) on specs/t68_K1_PART.json -> E-0191/out/f/t70t_randb1_1_t68_K1_PART.jsonl
for p in "$@"; do bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/run194t70t.sh rand 1 t68_K1_$p || exit 1; done
