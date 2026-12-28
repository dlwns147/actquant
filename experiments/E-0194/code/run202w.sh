#!/bin/bash
# run202w.sh SPEC.. (through gs14b.sh GPU run202w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill202.py: arm J of step 202 (joint202.py), ledger checked by verify179.py as arm Q. Smoke s179q with all checks on -> 's179q SMOKE PASS'. Accuracy cells of N4 at .60 (Q ran on this store, 50 slots)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill202.py --driver}; s=${s//s179\[wf\]/s179[wfq]}; s=${s//'[ ${h[4]} = joint179w ]'/'[ ${h[4]} = joint202 ]'}
for w in '$C/refill202.py --driver' 's179[wfq])' '[ ${h[4]} = joint202 ]'; do [[ $s == *"$w"* ]] || { echo "run202w: run179w.sh has changed ($w)"; exit 2; }; done
for j in "$@"; do [[ $j == s179q || $j == [qe]179???J* ]] || { echo "run202w: $j is not a spec of arm J"; exit 2; }; done
exec bash -c "$s" run202w "$@"
