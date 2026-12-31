#!/bin/bash
# k337.sh SPEC (container): hy337.py run SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.kv.log; export BS=${BS:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $(dirname $0); python3 -u hy337.py test || exit 3; python3 -u hy337.py run $1 > $L 2>&1; tail -n 60 $L | cut -c1-900; grep -q "hy337\] DONE" $L
