#!/bin/bash
# p73 worker (container aqrl_main, cwd E-0128, CUDA_VISIBLE_DEVICES by caller). usage: p73f.sh <tagfile> <name> <NW> <stride> <outdir> <kv:0|1> [A0]
# kv=1: K3 KV fake-quant ON (P68_NOKV unset), cost = cell - S_*_32 cell (state fp32, KV only), paired per window; teacher = p71/teacher_s<stride>.pt (A0, KV off).
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1
TF=$1; NM=$2; NW=$3; S=$4; OUT=$5; KV=$6; EXTRA=$7; mkdir -p $OUT p73/done
if [ "$KV" = 1 ]; then unset P68_NOKV; else export P68_NOKV=1; fi
[ -e p73/done/${NM}_s$S ] && { echo already done; exit 0; }
U=p73/urun_${NM}_s$S; rm -rf $U; python3 code71/p71mk.py $TF $U || exit 1
CELLS=$(sed "s#.*#PLAN=$U=&:1000#" $TF | paste -sd,); [ -n "$EXTRA" ] && CELLS="A0:0,$CELLS"
python -u code73/strided128_p73.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p71/teacher_s$S.pt --model $M --strides $S --n $NW --noscore-whole --pfx --out $OUT --cells "$CELLS"; rc=$?
rm -rf $U; [ $rc = 0 ] && touch p73/done/${NM}_s$S; exit $rc
