#!/bin/bash
# E-0168 p3 group-2 chain (gs15, aqrl_main): for each subset of the 12 new traces: capture (4 GPUs) -> drift table (4 GPUs) -> delete the capture.
B=/SSD/actquant_rloop/E-0168; P=$B/p3; cd $P
source /SSD/actquant_rloop/E-0128/code/env128g.sh
Tof() { python3 -c "import json;print([m['T'] for m in json.load(open('$P/split168.json'))['traces'] if m['k']==$1][0])"; }
# wait for group 1 workers
while [ "$(grep -c '^EXIT' $P/logs/drift_g1_gpu4.log $P/logs/drift_g1_gpu5.log $P/logs/drift_g1_gpu6.log $P/logs/drift_g1_gpu7.log | awk -F: '{s+=$2} END{print s}')" != 4 ]; do sleep 20; done
echo "G1 done $(date +%s)"
capw() { # gpu list...
  g=$1; shift; export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1; unset P68_NOKV; export CUDA_VISIBLE_DEVICES=$g
  for k in "$@"; do python3 -u /SSD/actquant_rloop/E-0165/code/cap165.py --out $P/capout/t$k --stream $P/streams/stream$k.pt --capdir $P/cap --tag t$k --T $(Tof $k) > $P/logs/cap_t$k.log 2>&1 || { echo "cap t$k FAILED"; touch $P/cap_failed; }; echo "cap t$k done $(date +%s)"; done; }
for S in X Y; do
  if [ $S = X ]; then L1="9 0"; L2="10 1"; L3="11"; L4="2"; TR=0,1,2,9,10,11; else L1="3 7"; L2="4 8"; L3="5"; L4="6"; TR=3,4,5,6,7,8; fi
  mkdir -p $P/cap $P/capout out_g2$S; rm -f $P/cap_failed
  ( capw 4 $L1 ) & ( capw 5 $L2 ) & ( capw 6 $L3 ) & ( capw 7 $L4 ) & wait
  [ -f $P/cap_failed ] && { echo "capture failed $S"; exit 1; }
  LENS=$(python3 -c "import json;m={x['k']:x['T'] for x in json.load(open('$P/split168.json'))['traces']};print(','.join(str(m[int(k)]) for k in '$TR'.split(',')))")
  T0=$(python3 -c "print(max(int(x) for x in '$LENS'.split(',')))")
  for g in 4 5 6 7; do
    L=$(for l in $(seq 0 23); do [ $((l%4)) = $((g-4)) ] && echo -n "$l,"; done); L=${L%,}
    ( export CUDA_VISIBLE_DEVICES=$g; for l in ${L//,/ }; do python3 -I -u $B/code/drift168.py --layers $l --traces $TR --lens $LENS --T0 $T0 --capdir $P/cap --out $P/out_g2$S >> $P/logs/drift_g2${S}_gpu$g.log 2>&1 || touch $P/drift_failed$S; done ) &
  done; wait
  [ -f $P/drift_failed$S ] && { echo "drift failed $S"; exit 1; }
  rm -rf $P/cap $P/capout; echo "subset $S done $(date +%s)"
done
echo "CHAIN EXIT 0 $(date +%s)"
