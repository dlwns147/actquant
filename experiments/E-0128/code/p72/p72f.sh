#!/bin/bash
# p72 worker (container aqrl_main, cwd E-0128, CUDA_VISIBLE_DEVICES set by caller). usage: p72f.sh <set> teach | <set> cells <tags...>  ; set = name of p72/<set>_traces.json
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; SET=$1; MODE=$2; shift 2
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1; unset P68_NOKV
A="--traces p72/${SET}_traces.json --items p72/${SET}_items.json --model $M --strides 16 --util ${P72_UTIL:-0.92} --kvtok ${P72_KVTOK:-500000} --pfx-off"
U=p72/urun; python3 code72/p72mk.py $U F32=x=0 H7=p69/conv/plan_H7.pt=6998368 DB7=p52/conv/plan_DB7.pt=6998368 HG7=p69/conv/plan_HG7.pt=6998368 H9=p69/conv/plan_H9p09.pt=9088096 DB9=p52/conv/plan_DB9p09.pt=9088096 || exit 1
if [ "$MODE" = teach ]; then
  python -u code72/strided128_p72.py ${A% --pfx-off} --cells PLAN=$U=F32:1000 --dump-teacher p72/teacher_${SET}.pt --out p72/tmp_t_$SET; exit $?; fi
CELLS=$(for t in "$@"; do echo -n "PLAN=$U=$t:1000,"; done); CELLS=${CELLS%,}
python -u code72/strided128_p72.py ${A% --pfx-off} --teacher-file p72/teacher_${SET}.pt --keep --out p72/cells_$SET --cells "$CELLS"
