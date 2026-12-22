#!/bin/bash
# run190r.sh PLAN... | smoke[:PLAN]: restore probe (brr190.py) on specs/r_PLAN_*.json (mkspecsr.py). Env as run190x.sh. out/r/r_PLAN_I.jsonl.kl.npz. smoke = r_smoke_0.json, plan W5S unless given.
# E93_MF = 90 (one batch) or 36 (--parts 3), taken from the largest spec; E93_MF_R forces it.
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/r logs; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_190r; [ "$E170_DM" = 1 ] || exit 2
FORCE=${E93_MF_R:-}
for a in "$@"; do n=${a%%:*}; p=$n; [ $n = smoke ] && { p=${a#smoke}; p=${p#:}; p=${p:-W5S}; }
  export E168_PLAN=/SSD/actquant_rloop/E-0190/plans/$p.pt; [ $p = DB7 ] && E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt; [ $p = HX1017 ] && E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt
  i=0; [ -f specs/r_${n}_0.json ] || { echo "no specs/r_${n}_0.json"; exit 1; }
  while [ -f specs/r_${n}_$i.json ]; do
    k=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['rows']))" specs/r_${n}_$i.json); m=$k; [ $k -le 36 ] && m=36; export E93_MF=${FORCE:-$m}
    python -u $C/brr190.py --spec specs/r_${n}_$i.json --out out/r/r_${n}_$i.jsonl > logs/r_${n}_$i.log 2>&1 || { tail -n 15 logs/r_${n}_$i.log; exit 1; }
    grep '^\[brr190\]' logs/r_${n}_$i.log; echo "$n $i ok"; i=$((i+1)); done; done
