#!/bin/bash
# E-0155 p1 worker (container aqrl_main; CUDA_VISIBLE_DEVICES set by caller). Copy of E-0128 p76f.sh; all outputs under /SSD/actquant_rloop/E-0155.
# usage: p155f.sh teach <nokv0|1> | plans <arm k3on|k3off> <outname> TAG=planfile=bytes...
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
R=/SSD/actquant_rloop/E-0155; D=$R/data
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; MODE=$1; ARM=$2; shift 2
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$R/code:/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1
unset P68_NOKV; [ "$ARM" = k3off ] && export P68_NOKV=1
A="--traces $D/c24_traces.json --items $D/c24_items.json --model $M --strides 16 --util 0.92 --kvtok 500000"
if [ "$MODE" = teach ]; then
  U=$R/urun/teach_$ARM; python3 /SSD/actquant_rloop/E-0128/code76/p76mk.py $U - || exit 1
  python -u $R/code/strided128_p155.py $A --cells PLAN=$U=F32:1000 --dump-teacher $D/teacher_c24b_$ARM.pt --out $R/out/tmp_t_$ARM; exit $?; fi
NM=$1; shift
U=$R/urun/$NM; python3 /SSD/actquant_rloop/E-0128/code76/p76mk.py $U - "$@" || exit 1
CELLS=$(for a in "$@"; do echo -n "PLAN=$U=${a%%=*}:1000,"; done); CELLS=${CELLS%,}
TF=$D/teacher_c24b_k3on.pt; [ "$ARM" = k3off ] && TF=$D/teacher_c24b_k3off.pt
python -u $R/code/strided128_p155.py $A --teacher-file $TF --keep --out $R/out/${ARM}_$NM --cells "$CELLS"; exit $?
