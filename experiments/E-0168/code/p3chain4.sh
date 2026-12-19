#!/bin/bash
# E-0168 p3 chain 4: drift on t4,t5 (captured at T=9088); t0 is dropped (engine-start assert at 4 lengths). Delete the captures after.
B=/SSD/actquant_rloop/E-0168; P=$B/p3; cd $P; source /SSD/actquant_rloop/E-0128/code/env128g.sh; ls cap | head -3; mkdir -p out_g2Z; rm -f drift_failedZ
for g in 4 5 6 7; do L=$(for l in $(seq 0 23); do [ $((l%4)) = $((g-4)) ] && echo -n "$l "; done)
  ( export CUDA_VISIBLE_DEVICES=$g; for l in $L; do python3 -I -u $B/code/drift168.py --layers $l --traces 4,5 --lens 9088,9088 --T0 9088 --capdir $P/cap --out $P/out_g2Z >> logs/drift_g2Z_gpu$g.log 2>&1 || touch drift_failedZ; done ) & done; wait
[ -f drift_failedZ ] && { echo "drift failed Z"; exit 1; }
rm -rf cap capout; echo "CHAIN4 EXIT 0 $(date +%s)"
