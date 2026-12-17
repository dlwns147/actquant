#!/bin/bash
# p76 worker (container aqrl_main, cwd E-0128; CUDA_VISIBLE_DEVICES set by caller). Trace-fed head-cost harness (p72 harness, K3 KV ON, PW chunk-16 replay, fp32 compute).
# usage: p76f.sh <set> teach | <set> plans <outname> TAG=planfile=bytes... | <set> heads <name> <tagfile> [nopfx]
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; SET=$1; MODE=$2; shift 2
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1; unset P68_NOKV
A="--traces p76/${SET}_traces.json --items p76/${SET}_items.json --model $M --strides 16 --util ${P76_UTIL:-0.92} --kvtok ${P76_KVTOK:-500000}"
if [ "$MODE" = teach ]; then
  U=p76/urun_teach; python3 code76/p76mk.py $U - || exit 1
  python -u code76/strided128_p76.py $A --cells PLAN=$U=F32:1000 --dump-teacher p76/teacher_${SET}.pt --out p76/tmp_t_$SET; exit $?; fi
NM=$1; shift
if [ "$MODE" = plans ]; then
  U=p76/urun_$NM; python3 code76/p76mk.py $U - "$@" || exit 1
  CELLS=$(for a in "$@"; do echo -n "PLAN=$U=${a%%=*}:1000,"; done); CELLS=${CELLS%,}
  python -u code76/strided128_p76.py $A --teacher-file p76/teacher_${SET}.pt --keep --out p76/cells_${SET}_$NM --cells "$CELLS"; exit $?; fi
TF=$1; PF=--pfx; [ "$2" = nopfx ] && PF=
U=p76/urun_$NM; python3 code76/p76mk.py $U $TF || exit 1
CELLS=$(sed "s#.*#PLAN=$U=&:1000#" $TF | paste -sd,)
python -u code76/strided128_p76.py $A $PF --teacher-file p76/teacher_${SET}.pt --keep --out p76/cells_${SET}_$NM --cells "$CELLS"; rc=$?
rm -rf $U; exit $rc
