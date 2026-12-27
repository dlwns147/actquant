#!/bin/bash
# run175.sh s175 | w175_00 | w175_01: step 175, the window check, joint175.py on one GPU. Functions, settings and output places are run158.sh's (its text up to the loop, read here, not edited): -> E-0194/b/NAME.jsonl{,.r157.npz,.w175.npz,..}, log E-0191/logs/NAME.log. A complete spec is not run again
#  s175 = smoke, all checks and code records on: s175 (joint175.py), s175o (joint158.py, the same rows without a coded window), check + same -> s175 SMOKE PASS / FAIL
C=$(cd "$(dirname "$0")" && pwd); a='for j in "$@"; do case $j in'; t=$(cat $C/run158.sh); [[ $t == *"$a"* ]] || { echo "run158.sh changed"; exit 3; }
b='for j in "$@"; do case $j in
 s175) b=0; export J157_CRC=1; J115_CHK=1 run s175 joint175.py || b=1; J115_CHK=1 run s175o joint158.py || b=1; unset J157_CRC
  python3 $C/mk175.py check s175 s175o || b=1; python3 $C/mk175.py same || b=1; [ $b = 0 ] && echo "s175 SMOKE PASS" || { echo "s175 SMOKE FAIL"; rc=1; };;
 w175_0[01]) run $j joint175.py && grep "^\[w175\]" $A/E-0191/logs/$j.log && python3 $C/mk175.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc'
exec bash -c "${t%%"$a"*}$b" "$C/run175.sh" "$@"
