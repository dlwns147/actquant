#!/bin/bash
# gr164.sh W ARM (aG bG cG): main run of step 164 on gs14 (container aqrl_e187, CPU, mk162c.py / main164.py); specs and results come back
#  split ARM   the outputs of queues q64ARM0, q64ARM1 -> outputs under the names of the 8 or 16 parts
#  end ARM     end rule: e35_d64ARM (texts that ended inside the thinking) and its queue form q35_64ARM, for run162c.sh; none = nothing to run
#  splitend ARM  q35_64ARM -> e35_d64ARM      grade ARM   ledger checks of all parts, results/pu_d64ARM_*, class c pu24_*. Prints no score
F=/login2-data/leesangjun/.ssh/origin.conf; W=$1 a=$2; case $a in [abc][A-Z]) ;; *) echo "arm: aG, bG or cG"; exit 2;; esac
case $W in split) X="python3 -u mk162c.py split q64${a}0 q64${a}1";; splitend) X="python3 -u mk162c.py split q35_64$a";; grade) X="python3 -u main164.py grade ${a:0:1} ${a:1}";;
 end) X="python3 -u main164.py end ${a:0:1} ${a:1} && { [ ! -e /SSD/actquant_rloop/E-0191/specs/e35_d64$a.json ] || python3 -u mk162c.py queue q35_64$a e35_d64$a; }";; *) sed -n 2,5p "$0"; exit 2;; esac
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src E170_DM=1; { $X; } 2>&1 | tail -20; exit \${PIPESTATUS[0]}'"; r=$?
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - \$(ls E-0191/specs/*35_*64$a.json E-0194/b/results/*d64$a*.jsonl 2>/dev/null)" 2>/dev/null | tar xf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop 2>/dev/null
exit $r
