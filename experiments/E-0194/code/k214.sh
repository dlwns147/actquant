#!/bin/bash
# k214.sh SPEC.. (through gs14b.sh GPU k214.sh SPEC): arms A, H, I of step 214 on the packed KV store, in the shape of k184.sh: run179kq.sh (light ledger copy; read when it starts, not edited) with refill214.py, bytes held against ledger214.py
#  s179ka         smoke (plan G79g4): tokens of the BF16 smoke s179a given (made first when missing, run214w.sh), all checks on, step records against it -> 's179ka SMOKE PASS'
#  any other      accuracy spec in 100 slots (RF_SLOTS overrides), files then under the plain name too. Never replaces a file
#  K214_DRY=1     prints the text that would run
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//--base refill179w.py/--base refill214.py}; s=${s//\[jpsufw\]/[jpsufwa]}; s=${s//'[[ $a != [fw] ]]'/'[[ $a != [fwa] ]]'}; s=${s//'bash $C/run179w.sh s179$a'/'bash $C/run214w.sh s179$a'}; s=${s//'$C/mk179.py check'/'$C/ledger214.py check'}
s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#' <<< "$s")      # one kernel cache for all drivers, as k187.sh; seed180.sh fills it on a Slurm node
for w in 'refill179kq.py --base refill214.py' 'TRITON_CACHE_DIR=/tmp/triton_all' 's179k[jpsufwa])' '[[ $a != [fwa] ]]' 'bash $C/run214w.sh s179$a' 'python3 $C/ledger214.py check'; do [[ $s == *"$w"* ]] || { echo "k214: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${K214_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
for j in "$@"; do
 case $j in s179k*) bash -c "$s" k214 $j || bad=1; continue;; esac
 ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k214 $j || { bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
