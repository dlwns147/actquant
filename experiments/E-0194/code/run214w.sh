#!/bin/bash
# run214w.sh SPEC.. (through gs14b.sh GPU run214w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill214.py, bytes held against ledger214.py: arms A, H, I of step 214. Smoke s179a with all checks on -> 's179a SMOKE PASS'
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill214.py --driver}; s=${s//s179\[wf\]/s179[wfa]}; s=${s//'$C/mk179.py check'/'$C/ledger214.py check'}
for w in '$C/refill214.py --driver' 's179[wfa])' 'python3 $C/ledger214.py check'; do [[ $s == *"$w"* ]] || { echo "run214w: run179w.sh has changed ($w)"; exit 2; }; done
exec bash -c "$s" run214w "$@"
