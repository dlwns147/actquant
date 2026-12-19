#!/bin/bash
# E-0168 p3 chain 2 (gs15 aqrl_main; lives in p3/code only): drift on the 5 captured traces of subset X (t0 failed at engine start), delete; then capture t0+Y (retry once), drift, delete.
B=/SSD/actquant_rloop/E-0168; P=$B/p3; cd $P
source /SSD/actquant_rloop/E-0128/code/env128g.sh
Tof() { python3 -c "import json;print([m['T'] for m in json.load(open('$P/split168.json'))['traces'] if m['k']==$1][0])"; }
drift() { # tag traces
  S=$1; TR=$2; mkdir -p out_g2$S
  LENS=$(python3 -c "import json;m={x['k']:x['T'] for x in json.load(open('$P/split168.json'))['traces']};print(','.join(str(m[int(k)]) for k in '$TR'.split(',')))"); T0=$(python3 -c "print(max(int(x) for x in '$LENS'.split(',')))")
  for g in 4 5 6 7; do L=$(for l in $(seq 0 23); do [ $((l%4)) = $((g-4)) ] && echo -n "$l "; done)
    ( export CUDA_VISIBLE_DEVICES=$g; for l in $L; do python3 -I -u $B/code/drift168.py --layers $l --traces $TR --lens $LENS --T0 $T0 --capdir $P/cap --out $P/out_g2$S >> logs/drift_g2${S}_gpu$g.log 2>&1 || touch drift_failed$S; done ) & done; wait
  [ -f drift_failed$S ] && { echo "drift failed $S"; exit 1; }; echo "drift $S done $(date +%s)"; }
capw() { g=$1; shift; export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1; unset P68_NOKV; export CUDA_VISIBLE_DEVICES=$g
  for k in "$@"; do for try in 1 2; do rm -f cap/t${k}_L*.pt; python3 -u /SSD/actquant_rloop/E-0165/code/cap165.py --out $P/capout/t$k --stream $P/streams/stream$k.pt --capdir $P/cap --tag t$k --T $(Tof $k) > logs/cap_t${k}_try$try.log 2>&1 && break; echo "cap t$k try $try failed"; done; [ -f cap/t${k}_L23.pt ] || touch cap_failed; echo "cap t$k done $(date +%s)"; done; }
drift X 1,2,9,10,11 || exit 1
rm -rf cap capout; mkdir -p cap capout; rm -f cap_failed
( capw 4 0 3 ) & ( capw 5 4 7 ) & ( capw 6 5 8 ) & ( capw 7 6 ) & wait
[ -f cap_failed ] && { echo "capture failed Y"; exit 1; }
drift Y 0,3,4,5,6,7,8 || exit 1
rm -rf cap capout; echo "CHAIN2 EXIT 0 $(date +%s)"
