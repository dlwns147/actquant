#!/bin/bash
# k256 (step 256) = k253.sh on refill256.py = k248.sh on the paired replay refill256.py: k248.sh SPEC.. = k207.sh (copy, step 245: heads may go up, go248.py, verify245.py) = k194.sh for arm V of step 207 on the packed KV store (the engine of arm X's accuracy runs): run179kq.sh (light ledger copy; read when it starts, not edited) with refill256.py under go248.py (fused state write that knows K), compile cache /tmp/triton_all, ledger checked by verify207.py
#  s207kv     smoke: tokens of the BF16 smoke s207v given (made first when missing), all checks on, step records against it -> 's207kv SMOKE PASS'
#  any other  accuracy spec q179?50V? (end rule e179?50V) in 100 slots (RF_SLOTS overrides), files then under the plain name too. Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//python -u \$C\/refill179kq.py --base refill179w.py/python -u \$C\/go207.py refill179kq.py --base refill256.py}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#' <<< "$s")
s=${s//s179k\[jpsufw\])/s207kv)}; s=${s//'a=${j#s179k}'/'a=${j#s207k}'}; s=${s//'[[ $a != [fw] ]] || [ -s $O/s179$a.jsonl ] || bash $C/run179w.sh s179$a'/'[ -s $O/s207$a.jsonl ] || bash $C/run207w.sh s207$a'}; s=${s//'$C/mk179kq.py'/'$C/mk207k.py'}
s=${s//')" = joint179w ]; then python3 $C/verify179.py'/')" = joint207 ]; then python3 $C/verify207.py'}
for w in '$C/go207.py refill179kq.py --base refill256.py' 'TRITON_CACHE_DIR=/tmp/triton_all' 's207kv)' 'a=${j#s207k}' 'bash $C/run207w.sh s207$a' '$C/mk207k.py forced' '$C/mk207k.py agree' ')" = joint207 ]; then python3 $C/verify207.py'; do [[ $s == *"$w"* ]] || { echo "k207: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
for w in '$C/go207.py refill179kq.py --base refill256.py' 'python3 $C/verify207.py'; do [[ $s == *"$w"* ]] || { echo "k248: text has changed ($w)"; exit 2; }; done
s=${s//'$C/go207.py refill179kq.py'/'$C/go248.py refill179kq.py'}; s=${s//'python3 $C/verify207.py'/'python3 $C/verify245.py'}
for j in "$@"; do [[ $j == s207kv || $j == [qe]179?50V* ]] || { echo "k207: $j is not a spec of arm V"; exit 2; }; done
new() { grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
for j in "$@"; do
 case $j in s207k*) o=$(bash -c "$s" k207 $j) || bad=1; new $j || { bad=1; o=${o//SMOKE PASS/smoke not counted}; }; printf '%s\n' "$o"; continue;; esac
 ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=$([[ $j == *_x0 ]] && echo 19 || echo 95) bash -c "$s" k207 $j || { bad=1; continue; }
 new ${j}_pk || { bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
