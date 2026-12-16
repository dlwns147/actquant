#!/bin/bash
# E-0128 p51: wait until gs15 GPU $1 has < 100 MiB twice 40 s apart (and no "p12acc.sh $1 " / "p50" worker), then run p51w.sh on shards 24-47 (loops again if the GPU was taken in between). Stops when no unclaimed shard is left.
G=$1; cd /SSD/actquant_rloop/E-0128 || exit 1
free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
while :; do
  left=$(for i in $(seq 24 47); do [ -d p51/claims/h$i ] || echo x; done | wc -l); [ "$left" = 0 ] && exit 0
  if free; then sleep 40; if free; then bash code/p51w.sh $G 24 47 > p51/w$G.out 2>&1; fi; fi; sleep 20
done
