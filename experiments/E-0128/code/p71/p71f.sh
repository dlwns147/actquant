#!/bin/bash
# p71 worker (container aqrl_main, cwd E-0128). usage: p71f.sh teach <stride> | cells <tagfile> <name> <N> <stride> [outdir]
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH P68_NOKV=1 E125_SYNC=1
mkdir -p p71/done
if [ "$1" = teach ]; then S=$2; [ -e p71/teacher_s$S.pt ] && exit 0
  python -u code69/strided128_p69.py --traces p47/traces_wt2.json --items p47/items_wt2.json --cells A0:0 --model $M --dump-teacher p71/teacher_s$S.pt --strides $S --out p71/tmp_teacher$S; rc=$?; rm -rf p71/tmp_teacher$S; exit $rc; fi
TF=$2; NM=$3; NW=$4; S=$5; OUT=${6:-p71/cells_s$S}; mkdir -p $OUT
[ -e p71/done/${NM}_s$S ] && { echo already done; exit 0; }
U=p71/urun_${NM}_s$S; rm -rf $U; python3 code71/p71mk.py $TF $U || exit 1
CELLS=$(sed "s#.*#PLAN=$U=&:1000#" $TF | paste -sd,)
python -u code69/strided128_p69f.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p71/teacher_s$S.pt --model $M --strides $S --n $NW --noscore-whole --pfx --out $OUT --cells "$CELLS"; rc=$?
rm -rf $U; [ $rc = 0 ] && touch p71/done/${NM}_s$S; exit $rc
