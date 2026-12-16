#!/bin/bash
# E-0128 p39 worker (gs15 aqrl_main). usage: p39run.sh <gpu> <TAG>...  Waits until no p37run chain is alive and GPU < 100 MiB, then runs p12acc.sh for each TAG in order.
G=$1; shift; R=/SSD/actquant_rloop/E-0128; X=/SSD/actquant_rloop/E-0132
for TAG in "$@"; do
  [ -d $X/claims12/$TAG ] && continue
  while :; do
    U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$U" -lt 100 ] && ! ps aux | grep -v grep | grep -q "p37run.sh $G "; then sleep 20; U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] && ! ps aux | grep -v grep | grep -q "p37run.sh $G " && break; fi
    sleep 60
  done
  bash $R/code/p12acc.sh $G $TAG || exit 1
done
