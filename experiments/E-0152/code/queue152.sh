#!/bin/bash
# usage: queue152.sh <gpu> <plan tags...>; runs each plan (2 docs, 16384 tokens, P=2048) sequentially on one GPU, skipping finished ones. Waits for the GPU to be free.
G=$1; shift; C=$(cd $(dirname $0); pwd)
for t in "$@"; do
  [ -f /SSD/actquant_rloop/E-0152/out/$t/d01.npz ] && continue
  while true; do bash $C/run152.sh $G $t $t --seed 0 --win 0:2; rc=$?; [ $rc = 0 ] && break; [ $rc = 3 ] && { sleep 20; continue; }; echo "$t failed rc=$rc" >> /SSD/actquant_rloop/E-0152/logs/queue_fail.txt; break; done
done
