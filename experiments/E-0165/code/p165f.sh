#!/bin/bash
# E-0165 whole-plan replay worker = E-0155 p155f.sh (plans mode, K3 on) with --sub (12 traces) and outputs under E-0165. usage: p165f.sh <outname> TAG=planfile=bytes...
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
R=/SSD/actquant_rloop/E-0165; D=/SSD/actquant_rloop/E-0155/data
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$R/code:/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1
unset P68_NOKV
A="--traces $D/c24_traces.json --items $D/c24_items.json --model $M --strides 16 --util 0.92 --kvtok 500000 --sub $R/sub12.json"
NM=$1; shift
U=$R/urun/$NM; python3 /SSD/actquant_rloop/E-0128/code76/p76mk.py $U - "$@" || exit 1
CELLS=$(for a in "$@"; do echo -n "PLAN=$U=${a%%=*}:1000,"; done); CELLS=${CELLS%,}
python -u $R/code/strided128_p155.py $A --teacher-file $R/data/teacher_12_k3on.pt --keep --out $R/out/k3on_$NM --cells "$CELLS"; exit $?
