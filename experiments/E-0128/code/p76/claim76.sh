#!/bin/bash
# p76 claim worker: bash claim76.sh <gpu> <set> <stage>; claims layer shards p76/tags/<stage>_L<j>.txt by mkdir lock; cwd /SSD/actquant_rloop/E-0128
G=$1; SET=$2; ST=$3; cd /SSD/actquant_rloop/E-0128 || exit 1; export CUDA_VISIBLE_DEVICES=$G; mkdir -p p76/claim_${SET}_$ST
for j in $(seq 0 23); do
  [ -s p76/tags/${ST}_L$j.txt ] || continue
  mkdir p76/claim_${SET}_$ST/L$j 2>/dev/null || continue
  echo "[claim76 gpu $G] $ST layer $j start $(date +%s)"
  if bash code76/p76f.sh $SET heads ${ST}_L$j p76/tags/${ST}_L$j.txt; then touch p76/claim_${SET}_$ST/L$j/done; else echo "[claim76 gpu $G] layer $j FAILED"; rmdir p76/claim_${SET}_$ST/L$j 2>/dev/null; rm -rf p76/claim_${SET}_$ST/L$j; fi
  echo "[claim76 gpu $G] $ST layer $j end $(date +%s)"
done
