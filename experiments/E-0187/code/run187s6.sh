#!/bin/bash
# run187s6.sh BATCH...: step 6b (HX1017 + quad engine, graph mode). Output out/s6/s6_BATCH.jsonl
cd /SSD/actquant_rloop/E-0187; mkdir -p out/s6; source code/env187.sh
for b in "$@"; do export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/s6_$b.json'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_s6; python -u code/br185.py --spec specs/s6_$b.json --out out/s6/s6_$b.jsonl > logs/s6_$b.log 2>&1 || { tail -5 logs/s6_$b.log; exit 1; }; echo "$b ok"; done
