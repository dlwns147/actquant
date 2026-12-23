#!/bin/bash
# run191z.sh ho NAME | law NAME:LAWPLAN:ENGINEPLAN: = run191x.sh / run191u.sh, but text and logs go to the project disk (calls/, git-ignored), because /data-store1 is at its quota
set -u; cd /SSD/actquant_rloop/E-0191; C=/SSD/actquant_rloop/work/rloop/experiments; O=$C/E-0191/calls; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32; k=$1; IFS=: read -r x g p <<< "$2"; L=$O/joblogs/$x.log
export E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/$x.json'))['rows']))") E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt
if [ $k = ho ]; then export TRITON_CACHE_DIR=/tmp/triton_191x; python -u $C/E-0190/code/br190.py --spec specs/$x.json --out $O/ho_out/$x.jsonl > $L 2>&1
else [ $p = HX1017 ] || exit 3; export E191_RSR=0 E191_LIN=$g TRITON_CACHE_DIR=/tmp/triton_191f PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-}; python -u $C/E-0191/code/lin191.py --spec specs/$x.json --out $O/f_out/$x.jsonl > $L 2>&1; fi || { tail -n 15 $L | cut -c1-500; exit 1; }
echo "$x ok"
