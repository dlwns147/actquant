#!/bin/bash
# chain113.sh MK RUN ARM: in one job: enforced end of a step 113 arm: e35 (texts that ended inside the thinking go on), force specs, all d113 parts, then grade by score114k.py
set -u; C=/SSD/actquant_rloop/work/rloop/experiments/E-0194/code; S=/SSD/actquant_rloop/E-0191/specs; a=$3; n=$(python3 -c "import json;print(len(json.load(open('$S/e35_d13$a.json'))['rows']))" 2>/dev/null || echo 0)
[ "$n" = 0 ] || bash $C/$2 e35_d13$a || exit 1
(cd $C && python3 $1 force $a) || exit 1
bash $C/$2 $(cd $S; ls d113_${a}_[0-9]*.json | sed 's/.json//') || exit 1
cd $C && python3 score114k.py grade $a
