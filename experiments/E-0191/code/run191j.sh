#!/bin/bash
# run191j.sh NAME...: step 2 forced replays, specs/NAME.json -> out/rep/NAME.jsonl(.tok.npz). cwd E-0191 in the container
set -u; cd /SSD/actquant_rloop/E-0191; mkdir -p out/rep logs; C=/SSD/actquant_rloop/work/rloop/experiments; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_191t PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-}
for x in "$@"; do S=specs/$x.json; read -r MF P < <(python3 -c "import json; s=json.load(open('$S')); print(len(s['rows']), s['plan'])"); export E93_MF=$MF E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt; case $P in HG7|W5S|W5E) export E168_PLAN=/SSD/actquant_rloop/E-0190/plans/$P.pt;; esac; [ $P = HX1017 ] && export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt
  python -u $C/E-0191/code/brin191.py --spec $S --out out/rep/$x.jsonl > logs/$x.log 2>&1 || { tail -n 20 logs/$x.log | cut -c1-600; exit 1; }; grep "brt191\|brin191\|br190\]" logs/$x.log | tail -3 | cut -c1-300; echo "$x ok"; done
