#!/bin/bash
# run185w.sh SPEC.. (through gs14b.sh GPU run185w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill185.py: arm Z of step 185. Smoke s179z with all checks on -> 's179z SMOKE PASS'. Accuracy cells of N4 at .60 (R, P, G, U, V, Q ran on this store, 50 slots)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill185.py --driver}; s=${s//s179\[wf\]/s179[wfz]}
for w in '$C/refill185.py --driver' 's179[wfz])'; do [[ $s == *"$w"* ]] || { echo "run185w: run179w.sh has changed ($w)"; exit 2; }; done
exec bash -c "$s" run185w "$@"
