#!/bin/bash
# laws of the uniform widths below 8 bit, forgetting on
for w in 4 3 2 6; do bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/q9_gpu.sh law $w || exit 1; done
