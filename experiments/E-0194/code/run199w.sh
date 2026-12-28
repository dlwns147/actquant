#!/bin/bash
# run199w.sh SPEC.. (through gs14b.sh GPU run199w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill199.py: arm O of step 199 (joint199.py), ledger checked by verify179.py as arm Q. Smoke s179o with all checks on -> 's179o SMOKE PASS'. Accuracy cells of N4 at .60 (Q ran on this store, 50 slots)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill199.py --driver}; s=${s//s179\[wf\]/s179[wfo]}; s=${s//'[ ${h[4]} = joint179w ]'/'[ ${h[4]} = joint199 ]'}
for w in '$C/refill199.py --driver' 's179[wfo])' '[ ${h[4]} = joint199 ]'; do [[ $s == *"$w"* ]] || { echo "run199w: run179w.sh has changed ($w)"; exit 2; }; done
for j in "$@"; do [[ $j == s179o || $j == [qe]179???O* ]] || { echo "run199w: $j is not a spec of arm O"; exit 2; }; done
exec bash -c "$s" run199w "$@"
