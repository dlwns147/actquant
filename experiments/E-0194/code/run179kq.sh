#!/bin/bash
# run179kq.sh = run179k.sh (read when it starts, not edited; same arguments and outputs) with refill179kq.py: the light ledger copy in the end check. For N16 on; a cell stays on one engine, so never for a cell begun with run179k.sh
#  also s179kw: smoke of joint179w (state path) on the packed store; the BF16 run s179w is made first when missing
#  FULL179_CHECK=1: every end check held against deepcopy; on in the smokes
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/run179k.sh)
s=${s//refill179k.py --base/refill179kq.py --base}; s=${s//\$C\/mk179k.py/\$C\/mk179kq.py}; s=${s//\[jpsuf\]/[jpsufw]}
s=${s//'[ $a != f ] || [ -s $O/s179f.jsonl ] || bash $C/run179w.sh s179f'/'[[ $a != [fw] ]] || [ -s $O/s179$a.jsonl ] || bash $C/run179w.sh s179$a'}
s=${s//export J115_CHK=1/export FULL179_CHECK=1 J115_CHK=1}; s=${s//unset J115_CHK;/unset J115_CHK FULL179_CHECK;}
for w in 'refill179kq.py --base' '[jpsufw]' '[[ $a != [fw] ]]' 'mk179kq.py agree' 'FULL179_CHECK=1 J115' 'unset J115_CHK FULL179_CHECK;'; do [[ $s == *"$w"* ]] || { echo "run179kq: run179k.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
exec bash -c "$s" run179kq "$@"
