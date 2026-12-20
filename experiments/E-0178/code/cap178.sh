#!/bin/bash
# E-0178 capture worker (Slurm or gs15 container). usage: cap178.sh "<trace list>" [extra args for the FIRST trace only, e.g. "--val --dump-w"]
# p5: $R/code/shadow/vllm113.py = E-0128 vllm113 + identity-in-range clamp of src/dst (warm-up dummy decode overflowed the block table when 4*max_model_len <= max_num_batched_tokens); bit-equal on T=608.
# One trace at a time: FP32-state reference run (cap165 pattern), per-layer recurrence inputs -> $R/cap/t{k}_L{j}.pt (non-verdict calibration traces of split178.json).
LIST="$1"; EXTRA="$2"; R=/SSD/actquant_rloop/E-0178
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $R || exit 1
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$R/code/shadow:/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1
export TRITON_CACHE_DIR=$R/triton_cap; unset P68_NOKV; mkdir -p $R/cap $R/out
for k in $LIST; do
  T=$(python3 -c "import json;print([t['T'] for t in json.load(open('$R/split178.json'))['traces'] if t['k']==$k][0])")
  s=$(date +%s); echo "START $s $(hostname) trace $k T $T"
  python3 -u $R/code/cap178.py --out $R/out/cap_t$k --stream $R/streams/stream$k.pt --capdir $R/cap --tag t$k --T $T $EXTRA; rc=$?
  e=$(date +%s); echo "EXIT $rc $e trace $k"; [ $rc = 0 ] || exit $rc
  EXTRA=""
done
