#!/bin/bash
# k193.sh SPEC.. (through gs14b.sh GPU k193.sh SPEC): arms E and W of step 193 on the packed KV store: run179kq.sh (light ledger copy; read when it starts, not edited) with refill193.py. Each arm on the engine of its parent: E as k190.sh (arm C), W as k187.sh (arm Y: go183.py, fused state write, compile cache /tmp/triton_all, ledger checked by verify179.py)
#  s179ke, s179kv   smokes of E, W: tokens of the BF16 smoke s179e / s179v given (made first when missing), all checks on, step records against it -> 's179ke SMOKE PASS'
#  any other        accuracy spec in 100 slots (RF_SLOTS overrides), files then under the plain name too. Never replaces a file. A run whose log does not show the edit (smoke: g = 2 x the original in prompt and kernels), or for W the new kernels, counts as failed
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//--base refill179w.py/--base refill193.py}; s=${s//\[jpsufw\]/[jpsufwev]}; s=${s//'[[ $a != [fw] ]]'/'[[ $a != [fwev] ]]'}; s=${s//'bash $C/run179w.sh s179$a'/'bash $C/run193w.sh s179$a'}; s=${s//')" = joint179w ]'/')" = joint193w ]'}
W=${s//python -u \$C\/refill179kq.py --base/python -u \$C\/go183.py refill179kq.py --base}; W=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#' <<< "$W")
for w in 'refill179kq.py --base refill193.py' 's179k[jpsufwev])' '[[ $a != [fwev] ]]' 'bash $C/run193w.sh s179$a' ')" = joint193w ]'; do [[ $s == *"$w"* && $W == *"$w"* ]] || { echo "k193: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
for w in '$C/go183.py refill179kq.py --base refill193.py' 'TRITON_CACHE_DIR=/tmp/triton_all'; do [[ $W == *"$w"* ]] || { echo "k193: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; echo "######## arm W"; printf '%s\n' "$W"; exit; }
for j in "$@"; do [[ $j == s179k[ev] || $j == [qe]179???[EW]* ]] || { echo "k193: $j is not a spec of arm E or W"; exit 2; }; done
arm() { case $1 in s179kv|?179???W*) echo W;; *) echo E;; esac; }
go() { if [ $(arm $1) = W ]; then E180_FUSE=1 bash -c "$W" k193 $1; else env -u E180_FUSE bash -c "$s" k193 $1; fi; }
seen() { # SPEC LOG: the edit was made, the kernels are the arm's
 local k; k=$(grep '^\[j193\] kappa 2: parameters at the end = the edited ones True' $L/$2.log) || { echo "$1: kappa 2 not seen in the log"; return 1; }; echo "$k"; [[ $1 != s179k* || $k == *PASS ]] || { echo "$1: the check of g is not PASS"; return 1; }
 [ $(arm $1) = E ] || grep "^\[k183\] launched" $L/$2.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
for j in "$@"; do
 case $j in s179k*) o=$(go $j) || bad=1; seen $j $j || { bad=1; o=${o//SMOKE PASS/smoke not counted}; }; printf '%s\n' "$o"; continue;; esac
 ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} go $j || { bad=1; continue; }
 seen $j ${j}_pk || { bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
