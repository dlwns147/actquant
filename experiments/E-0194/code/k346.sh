#!/bin/bash
# k346.sh SPEC.. (step 346; through gs14c.sh GPU k346.sh SPEC..) = k306f.sh / k214.sh / k184.sh with refill346.py: prompts from the file cache (pcache346.py), cuts of a step done together (cut346.py; driver joint300 only). Same outputs, names and checks; the driver in the spec picks the form
#  joint300            k300.sh's text, go300.py, base refill300.py, verify300.py      joint214   k214.sh's: base refill214.py, ledger214.py      joint184   k184.sh's: base refill184.py, mk179.py check
# RF_SLOTS overrides 100 slots. E346_CACHE=off, E346_VERIFY, E346_TIME, E346_EVERY, E346_OLD: see hook346.py, pcache346.py, cut346.py. K346_DRY=1 prints the text that would run. Never replaces a file
# One arm of a comparison should be through its prompts before the next starts, else both read them the slow way
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0
export PYTHONDONTWRITEBYTECODE=1
need() { local s=$1 w; shift; for w in "$@"; do [[ $s == *"$w"* ]] || { echo "k346: a script this one reads has changed ($w)"; return 1; }; done; }
text() { # DRIVER -> the run script
 local s; case $1 in
 joint300) s=$(KQ_DRY=1 bash $C/k300.sh) || return 1; need "$s" '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }' >&2 || return 1;;
 joint214) s=$(K214_DRY=1 bash $C/k214.sh) || return 1; need "$s" 'refill179kq.py --base refill214.py' 'ledger214.py check' >&2 || return 1; s=${s//--base refill214.py/--base refill346.py};;
 joint184) s=$(KQ_DRY=1 bash $C/run179kq.sh) || return 1; need "$s" 'refill179kq.py --base refill179w.py' >&2 || return 1; s=${s//--base refill179w.py/--base refill346.py};;
 *) echo "k346: driver $1 is not known here" >&2; return 1;; esac
 need "$s" 'grep "^\[pkv179k\]\|' >&2 || return 1; local a='grep "^\[pkv179k\]\|' b='grep "^\[t346\]\|^\[c346\]\|^\[br185\] admitted\|^\[pkv179k\]\|'
 printf '%s\n' "${s/"$a"/"$b"}"; }
for j in "$@"; do
 d=$(python3 -c "import json,sys;print(json.load(open('/SSD/actquant_rloop/E-0191/specs/$j.json'))['driver'])") || { bad=1; continue; }
 s=$(text $d) || { bad=1; continue; }; [ "${K346_DRY:-}" = 1 ] && { printf '%s\n' "$s"; continue; }
 ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 export E346_BASE=refill${d#joint}.py; [ $d = joint300 ] && export BASE300=refill346.py GO300=go300.py DRV300=joint300 VER300=verify300.py
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k346 $j || { echo "$j FAIL"; bad=1; continue; }
 grep -q '^\[t346\]' $L/${j}_pk.log || { echo "$j FAIL: refill346.py was not at work"; bad=1; }
 [ $d != joint300 ] || { grep -q "^\[k183\] coded writes: kern207.py / kern300.py" $L/${j}_pk.log && grep "^\[k183\] launched" $L/${j}_pk.log | grep -q "'fused[_row]*': [1-9]"; } || { echo "$j FAIL: the new kernels did not run"; bad=1; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
