#!/bin/bash
# run190w.sh SPEC.. (through gs14b.sh GPU run190w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill190.py: arm C of step 190. Smoke s179c with all checks on -> 's179c SMOKE PASS'. Accuracy cells of N4 at .60 (R, P, G, U, V, Q ran on this store, 50 slots)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill190.py --driver}; s=${s//s179\[wf\]/s179[wfc]}
for w in '$C/refill190.py --driver' 's179[wfc])'; do [[ $s == *"$w"* ]] || { echo "run190w: run179w.sh has changed ($w)"; exit 2; }; done
exec bash -c "$s" run190w "$@"
