#!/bin/bash
# tp159.sh ROW:tag ... : serving throughput windows (E-0126 p9 setting): 600 s window, pool 2,048 MATH items (E-0126 p6/pool2048.json), cap 16,384, continuous admission, MF tier 512 (memory-limited), E98T_MARGIN=4,
# production switches E126_S=1 + auto_max (+ 3-bit class 'rcwpfqfd' nw 4). Each item: ROW:tag.
mkdir -p /SSD/actquant_rloop/E-0159/results/tp; cd $TF5
for s in "$@"; do IFS=: read ROW TAG <<< "$s"
  E98T_MARGIN=4 E126_S=1 E126_AUTO=/SSD/actquant_rloop/E-0159/auto159.json:auto_max E93_MF=512 python -u /SSD/actquant_rloop/E-0159/e126/run126.py --row $ROW --name $TAG --out /SSD/actquant_rloop/E-0159/results/tp --items /SSD/actquant_rloop/E-0126/p6/pool2048.json --n 2048 --cap 16384 --window 600 --no-rows > /SSD/actquant_rloop/E-0159/logs/tp_$TAG.log 2>&1 || echo "FAILED $s"
done
