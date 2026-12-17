#!/bin/bash
# E-0128 p69f claim worker: bash claimf.sh <gpu> <N windows>; claims layer shards p69/A432/shardsf/L<j>.txt by mkdir lock (cwd /SSD/actquant_rloop/E-0128)
G=$1; NW=${2:-64}; cd /SSD/actquant_rloop/E-0128 || exit 1; export CUDA_VISIBLE_DEVICES=$G; mkdir -p p69/A432/claimf$NW
for j in $(seq 0 23); do
  mkdir p69/A432/claimf$NW/L$j 2>/dev/null || continue
  echo "[claimf gpu $G] layer $j start $(date +%s)"; bash code69/p69f.sh p69/A432/shardsf/L$j.txt L$j $NW || echo "[claimf gpu $G] layer $j FAILED rc $?"
  echo "[claimf gpu $G] layer $j end $(date +%s)"
done
