#!/bin/bash
# E-0179 S1 per-trace pipeline on ONE GPU (caller sets CUDA_VISIBLE_DEVICES): capture -> grad2_179 -> rep2_179 --rtn2 (24 GDN layers) -> delete captures. usage: run2_179.sh K
# capture settings = the known-good ones from S0 (util 0.85 for the 16K traces 3,4,5 and for 8,10; CAP_MML=11264 for 9,11 whose default max_model_len 10240 hits a vLLM warm-up illegal address).
R=/SSD/actquant_rloop/E-0179; R8=/SSD/actquant_rloop/E-0178; k=$1; mkdir -p $R/logs $R/grad2 $R/rep2 $R/cap
ts() { date +%s; }
case $k in 3|4|5|8|10) CAPARGS="--util 0.85";; 9|11) export CAP_MML=11264; CAPARGS="";; *) CAPARGS="";; esac
source /SSD/actquant_rloop/E-0128/code/env128g.sh; export TRITON_CACHE_DIR=$R/triton_g${CUDA_VISIBLE_DEVICES:-x} PYTHONPATH=/SSD/actquant_rloop/E-0163/code:$PYTHONPATH TRITON_F32_DEFAULT=ieee
S0=$(ts); echo "STAGE start t$k $S0 gpu=$CUDA_VISIBLE_DEVICES"
if [ ! -f $R/grad2/grad_t$k.pt ] || [ ! -f $R/rep2/t${k}_L23.npz ]; then
  [ -f $R/cap/t${k}_L23.pt ] || bash $R/code/cap179.sh "$k" "$CAPARGS" > $R/logs/s1_cap_t$k.log 2>&1 || { echo "FAIL cap"; exit 1; }
fi
S1=$(ts); echo "STAGE cap_done $S1 ($((S1-S0))s)"
if [ ! -f $R/grad2/grad_t$k.pt ]; then python3 -u $R/code/grad2_179.py --traces $k --out $R/grad2 $GRADARGS > $R/logs/s1_grad_t$k.log 2>&1 || { echo "FAIL grad"; exit 2; }; fi
S2=$(ts); echo "STAGE grad_done $S2 ($((S2-S1))s)"
python3 -I -u $R/code/rep2_179.py --layers $(seq -s, 0 23) --traces $k --capdir $R/cap --out $R/rep2 --wtn $R8/WT_norm.pt --graddir $R/grad2 --rtn2 > $R/logs/s1_rep_t$k.log 2>&1 || { echo "FAIL rep"; exit 3; }
S3=$(ts); echo "STAGE rep_done $S3 ($((S3-S2))s)"
rm -f $R/cap/t${k}_L*.pt $R/cap/t${k}_val.pt
echo "STAGE all_done $(ts) total $(( $(ts)-S0 ))s"
