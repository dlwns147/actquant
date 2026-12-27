#!/bin/bash
# k194.sh SPEC.. = k187.sh for arm X of step 194 (arm Y with cells_all.npz: every width open) on the packed KV store with the fused state write (kern183.py): run179kq.sh (light ledger copy; read when it starts, not edited) with refill187.py under go183.py, compile cache /tmp/triton_all; as k185.sh, ledger checked by verify179.py
#  s179ky     smoke: tokens of the BF16 smoke s179y given (made first when missing), all checks on, step records against it -> 's179ky SMOKE PASS'
#  any other  accuracy spec in 100 slots (RF_SLOTS overrides), files then under the plain name too, as k100f_183.sh. Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//python -u \$C\/refill179kq.py --base refill179w.py/python -u \$C\/go183.py refill179kq.py --base refill187.py}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#' <<< "$s")
s=${s//\[jpsufw\]/[jpsufwy]}; s=${s//'[[ $a != [fw] ]]'/'[[ $a != [fwy] ]]'}; s=${s//'bash $C/run179w.sh s179$a'/'bash $C/run187w.sh s179$a'}; s=${s//')" = joint179w ]'/')" = joint187 ]'}
for w in '$C/go183.py refill179kq.py --base refill187.py' 'TRITON_CACHE_DIR=/tmp/triton_all' 's179k[jpsufwy])' '[[ $a != [fwy] ]]' 'bash $C/run187w.sh s179$a' ')" = joint187 ]'; do [[ $s == *"$w"* ]] || { echo "k187: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
for j in "$@"; do [[ $j == s179ky || $j == [qe]179???X* ]] || { echo "k194: $j is not a spec of arm X"; exit 2; }; done
new() { grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
export E180_FUSE=1
for j in "$@"; do
 case $j in s179k*) o=$(bash -c "$s" k194 $j) || bad=1; new $j || { bad=1; o=${o//SMOKE PASS/smoke not counted}; }; printf '%s\n' "$o"; continue;; esac
 ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k194 $j || { bad=1; continue; }
 new ${j}_pk || { bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
