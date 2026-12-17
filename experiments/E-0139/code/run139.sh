#!/bin/bash
# E-0139 p1 worker (container aqrl_main). usage: run139.sh <ntraces> <outdir> [CHK]   CUDA_VISIBLE_DEVICES set by caller. Reference cell = p76 F32 (fp32 state, K3 KV on), traces c24[:n].
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; N=$1; export E139_OUT=$2; [ "$3" = CHK ] && export E139_CHK=1 E139_WIDTHS=2,3,32
export TRITON_CACHE_DIR=/tmp/triton139_$$
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1; unset P68_NOKV
U=p76/urun_e139_$$; python3 code76/p76mk.py $U - F32=x=0 || exit 1
python -u /SSD/actquant_rloop/E-0139/code/cap139.py --traces p76/c24_traces.json --items p76/c24_items.json --model $M --strides 16 --util 0.80 --kvtok 500000 --n $N \
  --teacher-file p76/teacher_c24.pt --out p76/cells_e139_$$ --cells PLAN=$U=F32:1000
rc=$?; rm -rf $U /tmp/triton139_$$; exit $rc
