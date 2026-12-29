#!/bin/bash
# gr289.sh end|grade WL|WP : read289.py on gs14 (container aqrl_e187, CPU), results back to /data-store1 (= gr179a.sh)
F=/login2-data/leesangjun/.ssh/origin.conf; D=/SSD/actquant_rloop; T=$D/e185/rloop/experiments/E-0194/code; H=$(cd "$(dirname "$0")" && pwd)
ssh -F $F gs02-gs14 "cat > $T/read289.py" < $H/read289.py
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd $D/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$D/E-0054/hybridquant/src E170_DM=1; python3 -u read289.py $* 2>&1 | tail -40; exit \${PIPESTATUS[0]}'"; r=$?
ssh -n -F $F gs02-gs14 "cd $D/e185/assets && tar cf - \$(ls E-0191/specs/e179${3:-a}50$2.json E-0194/b/results/*q179${3:-a}50$2*.json* 2>/dev/null)" 2>/dev/null | tar xf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop 2>/dev/null
exit $r
