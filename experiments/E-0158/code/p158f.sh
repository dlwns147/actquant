#!/bin/bash
# E-0158 p1 worker (container aqrl_main; CUDA_VISIBLE_DEVICES set by caller). p157f.sh copy with the p158 harness (fp32 -> plan switch, shadow-scale arm Y, stat hook + scoring).
# usage: p158f.sh <outname> <stride> TAG=planfile=bytes ...   env: P158_X = extra python args, P158_CELLS = cells string (default F32 + the given tags)
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
R=/SSD/actquant_rloop/E-0158; D=$R/data
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; NM=$1; ST=$2; shift 2
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$R/code:/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1 E74_OUT=1
unset P68_NOKV
U=$R/urun/$NM; python3 /SSD/actquant_rloop/E-0128/code76/p76mk.py $U - "$@" || exit 1
mkdir -p $R/dump $R/out
python -u $R/code/strided128_p158.py --traces $D/c24_traces.json --items $D/c24_items.json --model $M --strides $ST --util 0.92 --kvtok 500000 --dumpdir $R/dump --refdir $R/dump --out $R/out/$NM --wplan ${P158_WP:-/SSD/actquant_rloop/E-0128/p52/conv/plan_DB7.pt} $P158_X --cells "$P158_CELLS"; exit $?
