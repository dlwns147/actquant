#!/bin/bash
# k190.sh SPEC.. (through gs14b.sh GPU k190.sh SPEC): arm C of step 190 on the packed KV store: run179kq.sh (light ledger copy; read when it starts, not edited) with refill190.py
#  s179kc  smokes: tokens of the BF16 smoke s179c given (made first when missing), all checks on, step records against it -> 's179kc SMOKE PASS'
#  any other      accuracy spec in 100 slots (RF_SLOTS overrides), files then under the plain name too, as k100q_179.sh. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//--base refill179w.py/--base refill190.py}; s=${s//\[jpsufw\]/[jpsufwc]}; s=${s//'[[ $a != [fw] ]]'/'[[ $a != [fwc] ]]'}; s=${s//'bash $C/run179w.sh s179$a'/'bash $C/run190w.sh s179$a'}
for w in 'refill179kq.py --base refill190.py' 's179k[jpsufwc])' '[[ $a != [fwc] ]]' 'bash $C/run190w.sh s179$a'; do [[ $s == *"$w"* ]] || { echo "k190: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
for j in "$@"; do
 case $j in s179k*) bash -c "$s" k190 $j || bad=1; continue;; esac
 ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k190 $j || { bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
