#!/bin/bash
# run190s2.sh ARM CHUNK...: stage 2 (cwd /SSD/actquant_rloop/E-0190, started by sjobcmd190x.sh). Output out/s2/ARM_CHUNK.jsonl, logs/s2_ARM_CHUNK.log
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/s2; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; A=$1; shift; D=br190.py; [ $A = BDR ] && D=br190b.py
for c in "$@"; do S=specs/s2${A}_$c.json; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_190s2
  E190_LAM=32 E190_EPS=0.2 python -u $C/$D --spec $S --out out/s2/${A}_$c.jsonl > logs/s2_${A}_$c.log 2>&1 || { tail -15 logs/s2_${A}_$c.log; exit 1; }
  grep -a "^\[br190\] [rb]" logs/s2_${A}_$c.log | grep -v "\] row "; echo "$A $c ok"; done
