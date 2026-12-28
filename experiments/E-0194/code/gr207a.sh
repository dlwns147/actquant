#!/bin/bash
# gr207a.sh end|grade RATIO CLASS [ARMS] | read RATIO [CLASS] [--lead R --arms R,P,G,U] | test : read207a.py on gs14 (container aqrl_e187, CPU); end-rule specs and results come back to /data-store1 (step 207: gr179a.sh with read207a.py, which knows arm V at .50)
F=/login2-data/leesangjun/.ssh/origin.conf; D=/SSD/actquant_rloop; [ "$1" = test ] && V="READ179_DIR=/tmp/read179_$$" || V=
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd $D/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$D/E-0054/hybridquant/src E170_DM=1 $V; python3 -u read207a.py $* 2>&1 | tail -40; exit \${PIPESTATUS[0]}'"; r=$?
[ "$1" = end ] || [ "$1" = grade ] && ssh -n -F $F gs02-gs14 "cd $D/e185/assets && tar cf - \$(ls E-0191/specs/e179$3$2*.json E-0194/b/results/*q179$3$2*.json* 2>/dev/null)" 2>/dev/null | tar xf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop 2>/dev/null
exit $r
