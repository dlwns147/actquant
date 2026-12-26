#!/bin/bash
# chain123.sh ARM...: one arm of step 123 after the other, whole, on one GPU: natural texts bd23ARM_{00..06} (specs from mk123.py go), check, end rule e35, forced answers d123_ARM_i, check, grade by score123.py. Complete parts are kept (run123.sh), so a killed job is started again with the same line
# E7: natural texts and end rule are cut from D7's (D7 must be through its e35 part), then its own forced answers. chain123.sh D7 E7 does both
set -u; C=/SSD/actquant_rloop/work/rloop/experiments/E-0194/code; S=/SSD/actquant_rloop/E-0191/specs; O=/SSD/actquant_rloop/E-0194/b; [ $# -gt 0 ] || exit 2
for a in "$@"; do case $a in D7|D8|DX|E7|XL);; *) echo "no arm $a"; exit 2;; esac; done
for a in "$@"; do
if [ $a = E7 ]; then [ $O/d23E7_06.jsonl.info.json -nt $O/d23D7_06.jsonl.info.json ] && [ $O/d23E7_06.jsonl.info.json -nt $S/bd23E7_06.json ] || (cd $C && python3 mk123.py derive E7) || exit 1
else
 bash $C/run123.sh $(cd $S; ls bd23${a}_[0-9][0-9].json | sed 's/.json//') || exit 1
 [ -f $S/e35_d23$a.json ] && [ $S/e35_d23$a.json -nt $O/d23${a}_06.jsonl.info.json ] || (cd $C && python3 mk123.py end $a) || exit 1
 [ ! -f $S/e35_d23$a.json ] || bash $C/run123.sh e35_d23$a || exit 1
fi
[ -f $S/d123_${a}_0.json ] && [ $S/d123_${a}_0.json -nt $O/d23${a}_06.jsonl.info.json ] || (cd $C && python3 mk123.py force $a) || exit 1
bash $C/run123.sh $(cd $S; ls d123_${a}_[0-9]*.json | sed 's/.json//') || exit 1
(cd $C && python3 mk123.py check $a && python3 score123.py grade $a) || exit 1
done
