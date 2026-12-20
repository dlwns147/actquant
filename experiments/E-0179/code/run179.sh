#!/bin/bash
# E-0179 per-trace pipeline on ONE GPU (caller sets CUDA_VISIBLE_DEVICES): capture -> grad179 -> rep179 (24 GDN layers) -> delete captures. usage: run179.sh K
R=/SSD/actquant_rloop/E-0179; R8=/SSD/actquant_rloop/E-0178; k=$1; mkdir -p $R/logs $R/grad $R/rep $R/cap
ts() { date +%s; }
source /SSD/actquant_rloop/E-0128/code/env128g.sh; export TRITON_CACHE_DIR=$R/triton_g${CUDA_VISIBLE_DEVICES:-x} PYTHONPATH=/SSD/actquant_rloop/E-0163/code:$PYTHONPATH TRITON_F32_DEFAULT=ieee
S0=$(ts); echo "STAGE start t$k $S0 gpu=$CUDA_VISIBLE_DEVICES"
if [ ! -f $R/cap/t${k}_L23.pt ]; then bash $R/code/cap179.sh "$k" "$CAPARGS" > $R/logs/cap_t$k.log 2>&1 || { echo "FAIL cap"; exit 1; }; fi
S1=$(ts); echo "STAGE cap_done $S1 ($((S1-S0))s)"
if [ ! -f $R/grad/grad_t$k.pt ]; then python3 -u $R/code/grad179.py --traces $k --out $R/grad $GRADARGS > $R/logs/grad_t$k.log 2>&1 || { echo "FAIL grad"; exit 2; }; fi
S2=$(ts); echo "STAGE grad_done $S2 ($((S2-S1))s)"
python3 -I -u $R/code/rep179.py --layers $(seq -s, 0 23) --traces $k --capdir $R/cap --out $R/rep --wtn $R8/WT_norm.pt --graddir $R/grad $REPARGS > $R/logs/rep_t$k.log 2>&1 || { echo "FAIL rep"; exit 3; }
S3=$(ts); echo "STAGE rep_done $S3 ($((S3-S2))s)"
rm -f $R/cap/t${k}_L*.pt $R/cap/t${k}_val.pt
echo "STAGE all_done $(ts) total $(( $(ts)-S0 ))s"
