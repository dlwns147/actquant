#!/bin/bash
# E-0128 p51: after the p51wait.sh of GPU $1 has finished (shards 24-47 all claimed), take shards 23..0 (reverse; Slurm workers go 0..23) while GPU free.
G=$1; cd /SSD/actquant_rloop/E-0128 || exit 1
while pgrep -f "p51wait.sh $G\$" > /dev/null; do sleep 20; done
while :; do
  left=$(for i in $(seq 0 23); do [ -d p51/claims/$(printf h%02d $i) ] || echo x; done | wc -l); [ "$left" = 0 ] && exit 0
  U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "$U" -lt 100 ]; then sleep 40; U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$U" -lt 100 ]; then
      for i in $(seq 23 -1 0); do S=$(printf h%02d $i); mkdir p51/claims/$S 2>/dev/null || continue
        bash code/p51u.sh $G p51/shards/$S.txt p51/cells; rc=$?; [ $rc -ne 0 ] && { rmdir p51/claims/$S; break; }; done
    fi; fi; sleep 20
done
