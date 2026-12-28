#!/bin/bash
# run207w.sh SPEC.. (through gs14b.sh GPU run207w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill207.py under go207.py: arm V of step 207 (joint207.py), ledger checked by verify207.py
#  s207x  arm X's smoke s179y in V's words, K = 8 everywhere: 's207x SMOKE PASS', then test207.py x8 holds it against s179y. Needs no new constants
#  s207v  the smoke of arm V, all checks on: 's207v SMOKE PASS'. Needs V207_cmp.npz (run207l.sh)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//python -u \$C\/refill179w.py --driver/python -u \$C\/go207.py refill207.py --driver}; s=${s//s179\[wf\])/s207[vx])}; s=${s//'s179*,0) echo'/'s207*,0) echo'}; s=${s//'s179*) echo'/'s207*) echo'}
s=${s//'[ ${h[4]} = joint179w ]; then python3 $C/verify179.py'/'[ ${h[4]} = joint207 ]; then python3 $C/verify207.py'}; s=${s//'^\[s159\] [0-9]'/'^\[s159\] [0-9]\|^\[s207\]\|^\[k183\] launched'}
for w in 'python -u $C/go207.py refill207.py --driver' 's207[vx])' 's207*,0) echo' 's207*) echo' '[ ${h[4]} = joint207 ]; then python3 $C/verify207.py' '^\[s207\]'; do [[ $s == *"$w"* ]] || { echo "run207w: run179w.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
for j in "$@"; do [[ $j == s207[vx] || $j == [qe]179?50V* ]] || { echo "run207w: $j is not a spec of arm V"; exit 2; }; done
exec bash -c "$s" run207w "$@"
