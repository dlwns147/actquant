#!/bin/bash
# run195w.sh SPEC.. (through gs14b.sh GPU run195w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill195.py: arm K of step 195 (joint195.py), ledger checked by verify179.py as arm Q. Smoke s179h with all checks on -> 's179h SMOKE PASS'. Accuracy cells of N4 at .60 (Q ran on this store, 50 slots)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill195.py --driver}; s=${s//s179\[wf\]/s179[wfh]}; s=${s//'[ ${h[4]} = joint179w ]'/'[ ${h[4]} = joint195 ]'}
for w in '$C/refill195.py --driver' 's179[wfh])' '[ ${h[4]} = joint195 ]'; do [[ $s == *"$w"* ]] || { echo "run195w: run179w.sh has changed ($w)"; exit 2; }; done
for j in "$@"; do [[ $j == s179h || $j == [qe]179???K* ]] || { echo "run195w: $j is not a spec of arm K"; exit 2; }; done
exec bash -c "$s" run195w "$@"
