#!/bin/bash
# free runs with the linear law (linq191.py), NAME:LAWPLAN:ENGINEPLAN, specs/NAME.json -> out/f/NAME.jsonl
set -u; export E191_RSR=0; cd /SSD/actquant_rloop/E-0191; mkdir -p out/f logs; C=/SSD/actquant_rloop/work/rloop/experiments; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_191f PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-}
pl() { case $1 in DB7) echo /SSD/actquant_rloop/E-0189/plans/DB7.pt;; HX1017) echo /SSD/actquant_rloop/E-0183/plans/HX1017.pt;; *) echo /SSD/actquant_rloop/E-0190/plans/$1.pt;; esac; }
for y in "$@"; do

  IFS=: read -r x g p <<< "$y"; export E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/$x.json'))['rows']))"); E191_LIN=$g E168_PLAN=$(pl $p) python -u $C/E-0191/code/linq191.py --spec specs/$x.json --out out/f/$x.jsonl > logs/f_$x.log 2>&1 || { tail -n 20 logs/f_$x.log | cut -c1-600; exit 1; }; grep "linq191\|br190\]" logs/f_$x.log | tail -n 3 | cut -c1-250; echo "$x ok"; done
