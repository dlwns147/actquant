# eq181.sh OLDPATH NEWPATH OUT [LAYERS=0,5] [ONLY=2] [S=4] ; env: E171_PT, EQ_CHK
source /SSD/actquant_rloop/E-0181/code/stages/env181.sh
EQ_OLD=$1 EQ_NEW=$2 python3 -u /SSD/actquant_rloop/E-0181/code/eqk171.py $3 256 ${6:-4} ${4:-0,5} ${5:-2} 3 > $3.log 2>&1
grep -E "^DM|DIFF|elements|first" $3.log | head -${HEADN:-40}
