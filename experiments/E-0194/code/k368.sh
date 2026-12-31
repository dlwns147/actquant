#!/bin/bash
# k368.sh SPEC.. (step 368; through gs14c.sh GPU k368.sh SPEC..) = k361.sh's text (read, not edited), driver joint184 | joint214, bytes and widths held against ledger368.py (a final width a layer). K358_DRY=1 prints what would run. K368_CHK=1: all of the driver's checks on (smoke)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/k361.sh); a=' esac || { bad=1; continue; }'
b=$a$'\n case $d in joint214) s=$(rep "$s" \'$C/ledger214.py check\' \'$C/ledger368.py check\');; joint184) s=$(rep "$s" \'$C/mk179.py check\' \'$C/ledger368.py check\');; *) echo "k368: arms of PM-KVQ only"; false;; esac || { bad=1; continue; }'
[ "$(grep -cF "$a" <<< "$s")" = 1 ] || { echo "k368: k361.sh has changed"; exit 2; }
s=${s//"$a"/"$b"}; [ "${K368_CHK:-}" = 1 ] && export J115_CHK=1 W179_ROWS=8 W179_LAYERS=0,1,2,3,4,5,6,7
exec bash -c "$s" $C/k368.sh "$@"
