#!/bin/bash
# E-0165 teacher dump for the 12-trace batch (fp32 state, K3 on), same batched path as the cells (E-0155 p155f.sh teach mode with --sub).
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
R=/SSD/actquant_rloop/E-0165; D=/SSD/actquant_rloop/E-0155/data; M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$R/code:/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1
unset P68_NOKV; mkdir -p $R/data
A="--traces $D/c24_traces.json --items $D/c24_items.json --model $M --strides 16 --util 0.92 --kvtok 500000 --sub $R/sub12.json"
U=$R/urun/teach; python3 /SSD/actquant_rloop/E-0128/code76/p76mk.py $U - || exit 1
python -u $R/code/strided128_p155.py $A --cells PLAN=$U=F32:1000 --dump-teacher $R/data/teacher_12_k3on.pt --out $R/out/tmp_teacher; exit $?
