#!/bin/bash
# k325.sh SPEC (container): hy325.py run SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.cl.log; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $(dirname $0); [ -n "$TESTED" ] || python3 -u hy325.py test || exit 3; python3 -u hy325.py run $1 > $L 2>&1; tail -n 12 $L | cut -c1-2500; grep -q "hy322\] DONE" $L
