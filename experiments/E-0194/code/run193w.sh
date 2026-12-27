#!/bin/bash
# run193w.sh SPEC.. (through gs14b.sh GPU run193w.sh SPEC..): run179w.sh (read when it starts, not edited; BF16 KV store) with refill193.py: arms E (= C + kappa 2) and W (= Y + kappa 2; ledger checked by verify179.py) of step 193. Smokes s179e (arm E), s179v (arm W) with all checks on -> 's179e SMOKE PASS'
#  counted only when the log says that the edit was made and, in a smoke, that g is 2 x the original's in the prompt and at the kernels
C=$(cd "$(dirname "$0")" && pwd); L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(<$C/run179w.sh); s=${s//refill179w.py --driver/refill193.py --driver}; s=${s//s179\[wf\]/s179[wfev]}; s=${s//'[ ${h[4]} = joint179w ]'/'[ ${h[4]} = joint193w ]'}
for w in '$C/refill193.py --driver' 's179[wfev])' '[ ${h[4]} = joint193w ]'; do [[ $s == *"$w"* ]] || { echo "run193w: run179w.sh has changed ($w)"; exit 2; }; done
for j in "$@"; do [[ $j == s179[ev] || $j == [qe]179???[EW]* ]] || { echo "run193w: $j is not a spec of arm E or W"; exit 2; }; done
for j in "$@"; do o=$(bash -c "$s" run193w $j) || bad=1; k=$(grep '^\[j193\] kappa 2: parameters at the end = the edited ones True' $L/$j.log); [ -n "$k" ] && { [[ $j != s179* ]] || [[ $k == *PASS ]]; } || { bad=1; o=${o//SMOKE PASS/smoke not counted}; o=${o//$j complete/$j not counted}; echo "$j: kappa 2 not seen in the log"; }; echo "$k"; printf '%s\n' "$o"; done; exit $bad
