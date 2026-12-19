#!/bin/bash
# E-0168 p3 chain 3: drift on captured Y traces 3,6,7,8, delete; then capture t0,t4,t5 (engine-start assert at their full length; retried at T-128, T-256), drift, delete.
B=/SSD/actquant_rloop/E-0168; P=$B/p3; cd $P; source /SSD/actquant_rloop/E-0128/code/env128g.sh
declare -A TT; for k in 0 3 4 5 6 7 8; do TT[$k]=$(python3 -c "import json;print([m['T'] for m in json.load(open('$P/split168.json'))['traces'] if m['k']==$k][0])"); done
drift() { S=$1; TR=$2; LENS=$3; T0=$4; mkdir -p out_g2$S
  for g in 4 5 6 7; do L=$(for l in $(seq 0 23); do [ $((l%4)) = $((g-4)) ] && echo -n "$l "; done)
    ( export CUDA_VISIBLE_DEVICES=$g; for l in $L; do python3 -I -u $B/code/drift168.py --layers $l --traces $TR --lens $LENS --T0 $T0 --capdir $P/cap --out $P/out_g2$S >> logs/drift_g2${S}_gpu$g.log 2>&1 || touch drift_failed$S; done ) & done; wait
  [ -f drift_failed$S ] && { echo "drift failed $S"; exit 1; }; echo "drift $S done $(date +%s)"; }
drift Y 3,6,7,8 ${TT[3]},${TT[6]},${TT[7]},${TT[8]} 14080 || exit 1
rm -rf cap capout; mkdir -p cap capout; rm -f cap_failed
capw() { g=$1; k=$2; export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1; unset P68_NOKV; export CUDA_VISIBLE_DEVICES=$g
  for d in 0 128 256 384; do T=$((TT[$k]-d)); rm -f cap/t${k}_L*.pt; python3 -u /SSD/actquant_rloop/E-0165/code/cap165.py --out $P/capout/t$k --stream $P/streams/stream$k.pt --capdir $P/cap --tag t$k --T $T > logs/cap_t${k}_T$T.log 2>&1 && { echo "cap t$k ok T=$T"; echo $T > cap/T_$k; return; }; echo "cap t$k T=$T failed"; done; touch cap_failed; }
( capw 4 0 ) & ( capw 5 4 ) & ( capw 6 5 ) & wait
[ -f cap_failed ] && { echo "capture failed Z"; exit 1; }
LZ=$(cat cap/T_0),$(cat cap/T_4),$(cat cap/T_5); drift Z 0,4,5 $LZ $(cat cap/T_4) || exit 1
rm -rf cap capout; echo "CHAIN3 EXIT 0 $(date +%s)"
