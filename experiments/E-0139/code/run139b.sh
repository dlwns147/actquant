#!/bin/bash
# E-0139 p2 worker. usage: run139b.sh <ntraces> <outdir>   env E139_LAYER, E139_STOP (smoke). Reference cell = p76 F32, traces c24[:n].
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; N=$1; export E139_OUT=$2
export TRITON_CACHE_DIR=/tmp/triton139b_$$
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1; unset P68_NOKV
U=p76/urun_e139b_$$; python3 code76/p76mk.py $U - F32=x=0 || exit 1
python -u /SSD/actquant_rloop/work/rloop/experiments/E-0139/code/cap139b.py --traces p76/c24_traces.json --items p76/c24_items.json --model $M --strides 16 --util 0.80 --kvtok 500000 --n $N \
  --teacher-file p76/teacher_c24.pt --out p76/cells_e139b_$$ --cells PLAN=$U=F32:1000
rc=$?; rm -rf $U /tmp/triton139b_$$; exit $rc
