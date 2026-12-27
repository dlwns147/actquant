#!/bin/bash
# run184w.sh SPEC.. (through gs14b.sh GPU run184w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill184.py: arms N and M of step 184. Smokes s179n, s179m with all checks on -> 's179n SMOKE PASS'. Accuracy cells of N4 at .60 (R, P, G, U, V, Q ran on this store, 50 slots)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill184.py --driver}; s=${s//s179\[wf\]/s179[wfnm]}
for w in '$C/refill184.py --driver' 's179[wfnm])'; do [[ $s == *"$w"* ]] || { echo "run184w: run179w.sh has changed ($w)"; exit 2; }; done
exec bash -c "$s" run184w "$@"
