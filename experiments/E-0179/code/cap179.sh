#!/bin/bash
# E-0179 capture worker (copy of cap178.sh; captures -> /SSD/actquant_rloop/E-0179/cap). usage: cap179.sh "<trace list>"  (CUDA_VISIBLE_DEVICES set by caller)
# shadow dir is E-0178's (read-only use via PYTHONPATH); split/streams are E-0178's.
LIST="$1"; EXTRA="$2"; R=/SSD/actquant_rloop/E-0179; R8=/SSD/actquant_rloop/E-0178
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $R || exit 1
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$R8/code/shadow:/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1
export TRITON_CACHE_DIR=$R/triton_cap_g${CUDA_VISIBLE_DEVICES:-x}; unset P68_NOKV; mkdir -p $R/cap $R/out
for k in $LIST; do
  T=$(python3 -c "import json;print([t['T'] for t in json.load(open('$R8/split178.json'))['traces'] if t['k']==$k][0])")
  s=$(date +%s); echo "START $s $(hostname) trace $k T $T"
  python3 -u $R/code/cap179.py --out $R/out/cap_t$k --stream $R8/streams/stream$k.pt --capdir $R/cap --tag t$k --T $T $EXTRA; rc=$?
  e=$(date +%s); echo "EXIT $rc $e trace $k"; [ $rc = 0 ] || exit $rc
  EXTRA=""
done
