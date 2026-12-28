#!/bin/bash
# run211w.sh s179b (through gs14b.sh): run179w.sh (read when it starts, not edited; BF16 KV store) with refill211.py under go211.py: smoke of arm B of step 211, the texts and tables of s179y, all checks on -> 's179b SMOKE PASS'
C=$(cd "$(dirname "$0")" && pwd); export E211_ND=1; s=$(<$C/run179w.sh); s=${s//python -u \$C\/refill179w.py --driver/python -u \$C\/go211.py refill211.py --driver}; s=${s//s179\[wf\]/s179[wfb]}; s=${s//'[ ${h[4]} = joint179w ]'/'[ ${h[4]} = joint211 ]'}; s=${s//'^\[s159\] [0-9]'/'^\[s159\] [0-9]\|^\[d211\]\|^\[j211\]\|^\[k183\] launched'}
for w in '$C/go211.py refill211.py --driver' 's179[wfb])' '[ ${h[4]} = joint211 ]' '^\[d211\]'; do [[ $s == *"$w"* ]] || { echo "run211w: run179w.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
[ "$*" = s179b ] || { echo "run211w: only the smoke s179b"; exit 2; }
bash -c "$s" run211w s179b && grep "^\[k183\] launched" /SSD/actquant_rloop/E-0191/logs/s179b.log | grep -q "'fused[_row]*': [1-9]" && grep -q "^\[d211\] kernels that ran took it: True" /SSD/actquant_rloop/E-0191/logs/s179b.log || { echo "s179b: failed, or the new kernels did not run"; exit 1; }
