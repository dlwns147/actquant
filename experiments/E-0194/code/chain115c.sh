#!/bin/bash
# chain115c.sh AP: = chain115.sh for the arm of joint115c.py, with check and end in front (they need the seven parts bd15AP_*): e35 (texts that ended inside the thinking go on), force specs, all d115_AP parts, check again, then grade by score115c.py
set -u; C=/SSD/actquant_rloop/work/rloop/experiments/E-0194/code; S=/SSD/actquant_rloop/E-0191/specs; a=$1; [ "$a" = AP ] || exit 2
(cd $C && python3 mk115c.py check $a && python3 mk115c.py end $a) || exit 1
[ ! -f $S/e35_d15$a.json ] || bash $C/run115c.sh e35_d15$a || exit 1
(cd $C && python3 mk115c.py force $a) || exit 1
bash $C/run115c.sh $(cd $S; ls d115_${a}_[0-9]*.json | sed 's/.json//') || exit 1
cd $C && python3 mk115c.py check $a && python3 score115c.py grade $a
