#!/bin/bash
# E-0128 p55 detached waiter+worker (aqrl_main). usage: p55w.sh <gpu>. Loops: wait until GPU <g> < 100 MiB twice 40 s apart (not 3,6), claim shard p55/shards/h<NN> (mkdir p55/claims), run p55u.sh. Exits when no shard is left.
G=$1; X=/SSD/actquant_rloop/E-0128; cd $X || exit 1; mkdir -p p55/claims p55/cells logs
free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
while :; do
  left=$(for i in $(seq 0 11); do [ -d p55/claims/$(printf h%02d $i) ] || echo x; done | wc -l); [ "$left" = 0 ] && exit 0
  if free; then sleep 40; if free; then
    for i in $(seq 0 11); do S=$(printf h%02d $i); mkdir p55/claims/$S 2>/dev/null || continue
      bash code/p55u.sh $G p55/shards/$S.txt p55/cells; rc=$?; [ $rc -ne 0 ] && rmdir p55/claims/$S; break; done
  fi; fi; sleep 20
done
