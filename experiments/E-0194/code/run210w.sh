#!/bin/bash
# run210w.sh s179t (through gs14b.sh): run179w.sh (read when it starts, not edited; BF16 KV store) with refill210.py under go210.py: smoke of arm T of step 210, the texts and tables of s179y, all checks on -> 's179t SMOKE PASS'
C=$(cd "$(dirname "$0")" && pwd); export E210_D3=1; s=$(<$C/run179w.sh); s=${s//python -u \$C\/refill179w.py --driver/python -u \$C\/go210.py refill210.py --driver}; s=${s//s179\[wf\]/s179[wft]}; s=${s//'[ ${h[4]} = joint179w ]'/'[ ${h[4]} = joint210 ]'}; s=${s//'^\[s159\] [0-9]'/'^\[s159\] [0-9]\|^\[d210\]\|^\[j210\]\|^\[k183\] launched'}
for w in '$C/go210.py refill210.py --driver' 's179[wft])' '[ ${h[4]} = joint210 ]' '^\[d210\]'; do [[ $s == *"$w"* ]] || { echo "run210w: run179w.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
[ "$*" = s179t ] || { echo "run210w: only the smoke s179t"; exit 2; }
bash -c "$s" run210w s179t && grep "^\[k183\] launched" /SSD/actquant_rloop/E-0191/logs/s179t.log | grep -q "'fused[_row]*': [1-9]" || { echo "s179t: failed, or the new kernels did not run"; exit 1; }
