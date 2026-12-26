#!/bin/bash
# chain115.sh ARM: = chain113.sh for step 115: e35 (texts that ended inside the thinking go on), force specs, all d113 parts, then grade by score115.py
set -u; C=/SSD/actquant_rloop/work/rloop/experiments/E-0194/code; S=/SSD/actquant_rloop/E-0191/specs; a=$1; n=$(python3 -c "import json;print(len(json.load(open('$S/e35_d15$a.json'))['rows']))" 2>/dev/null || echo 0)
[ "$n" = 0 ] || bash $C/run115b.sh e35_d15$a || exit 1
(cd $C && python3 mk115b.py force $a) || exit 1
bash $C/run115b.sh $(cd $S; ls d115_${a}_[0-9]*.json | sed 's/.json//') || exit 1
cd $C && python3 score115.py grade $a
