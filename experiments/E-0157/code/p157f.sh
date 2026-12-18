#!/bin/bash
# E-0157 p1 worker (container aqrl_main; CUDA_VISIBLE_DEVICES set by caller). p155f.sh copy, but fq125 of code74 (PW queue kept across chunks, per-token deployed steps), stride 128, state-only.
# usage: p157f.sh <outname> <stride> TAG=planfile=bytes ...   (cells: F32 dumps the fp32 reference states, other tags compare against them)
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
R=/SSD/actquant_rloop/E-0157; D=/SSD/actquant_rloop/E-0157/data
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; NM=$1; ST=$2; shift 2
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$R/code:/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 E74_REPLAY=1 E74_OUT=1
unset P68_NOKV
U=$R/urun/$NM; python3 /SSD/actquant_rloop/E-0128/code76/p76mk.py $U - "$@" || exit 1
CELLS=$(for a in "$@"; do echo -n "PLAN=$U=${a%%=*}:1000,"; done); CELLS=${CELLS%,}
mkdir -p $R/dump $R/out
CELLS0="PLAN=$U=F32:1000,"; [ -n "$P157_NOREF" ] && CELLS0=""   # P157_NOREF=1: the fp32 reference states are already in $R/dump (written by an earlier run, same traces and code)
python -u $R/code/strided128_p157.py --traces $D/c24_traces.json --items $D/c24_items.json --model $M --strides $ST --util 0.92 --kvtok 500000 --state-only --dumpdir $R/dump --refdir $R/dump --out $R/out/$NM $P157_X --cells "$CELLS0$CELLS"; exit $?
