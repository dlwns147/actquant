#!/bin/bash
# run192w.sh SPEC.. (through gs14b.sh GPU run192w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill192.py: arm D of step 192b. Smoke s179d with all checks on -> 's179d SMOKE PASS'. Accuracy cells of N4 at .60 (R, P, G, U, V, Q ran on this store, 50 slots)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill192.py --driver}; s=${s//s179\[wf\]/s179[wfd]}
for w in '$C/refill192.py --driver' 's179[wfd])'; do [[ $s == *"$w"* ]] || { echo "run192w: run179w.sh has changed ($w)"; exit 2; }; done
exec bash -c "$s" run192w "$@"
