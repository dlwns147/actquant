#!/bin/bash
# k192.sh SPEC.. (through gs14b.sh GPU k192.sh SPEC): arm D of step 192b on the packed KV store: run179kq.sh (light ledger copy; read when it starts, not edited) with refill192.py
#  s179kd  smokes: tokens of the BF16 smoke s179d given (made first when missing), all checks on, step records against it -> 's179kd SMOKE PASS'
#  any other      accuracy spec in 100 slots (RF_SLOTS overrides), files then under the plain name too, as k100q_179.sh. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//--base refill179w.py/--base refill192.py}; s=${s//\[jpsufw\]/[jpsufwd]}; s=${s//'[[ $a != [fw] ]]'/'[[ $a != [fwd] ]]'}; s=${s//'bash $C/run179w.sh s179$a'/'bash $C/run192w.sh s179$a'}
for w in 'refill179kq.py --base refill192.py' 's179k[jpsufwd])' '[[ $a != [fwd] ]]' 'bash $C/run192w.sh s179$a'; do [[ $s == *"$w"* ]] || { echo "k192: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
for j in "$@"; do
 case $j in s179k*) bash -c "$s" k192 $j || bad=1; continue;; esac
 ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k192 $j || { bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
