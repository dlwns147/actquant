#!/bin/bash
# run187w.sh SPEC.. (through gs14b.sh GPU run187w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill187.py: arm Y of step 187 (joint187.py), ledger checked by verify179.py as arm Q. Smoke s179y with all checks on -> 's179y SMOKE PASS'. Accuracy cells of N4 at .60 (Q ran on this store, 50 slots)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill187.py --driver}; s=${s//s179\[wf\]/s179[wfy]}; s=${s//'[ ${h[4]} = joint179w ]'/'[ ${h[4]} = joint187 ]'}
for w in '$C/refill187.py --driver' 's179[wfy])' '[ ${h[4]} = joint187 ]'; do [[ $s == *"$w"* ]] || { echo "run187w: run179w.sh has changed ($w)"; exit 2; }; done
for j in "$@"; do [[ $j == s179y || $j == [qe]179???Y* ]] || { echo "run187w: $j is not a spec of arm Y"; exit 2; }; done
exec bash -c "$s" run187w "$@"
