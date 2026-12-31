#!/bin/bash
# k333c.sh SPEC (container): hy333c.py run SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.c.log; export BS=${BS:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $(dirname $0); python3 -u hy333c.py run $1 > $L 2>&1; tail -n 60 $L | cut -c1-900; grep -q "hy333\] DONE" $L
