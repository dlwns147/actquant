#!/bin/bash
# sync187s4.sh : copy the step-4 code (lab experiments/E-0187/code) + specs (cluster tree) to the gs14 asset tree used by container aqrl_e187,
# then compare sha256 on both ends (exit 1 on any mismatch). Run once before the first gs14 step-4 job (no GPU use).
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187; C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187; R=/SSD/actquant_rloop/e185/assets/E-0187
S="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"
F="code/hook187s4.py code/br187s4.py code/run187s4.sh"
cp $X/code/hook187s4.py $X/code/br187s4.py $X/code/run187s4.sh $C/code/
SP=$(cd $C && ls specs/s4*.json)
(cd $C && tar cf - $F $SP) | $S "tar xf - -C $R"
L=$(cd $C && sha256sum $F $SP | sort); RR=$($S "cd $R && sha256sum $F $SP" | sort)
[ "$L" = "$RR" ] && { echo "sync ok: $(echo "$L" | wc -l) files"; exit 0; } || { echo "SHA MISMATCH"; diff <(echo "$L") <(echo "$RR"); exit 1; }
