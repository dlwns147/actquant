#!/bin/bash
# E-0128 p69f worker (container aqrl_main, cwd /SSD/actquant_rloop/E-0128): A432 arm, prefix reuse, --noscore-whole, N windows.
# usage: p69f.sh <tagfile> <name> <N windows> [outdir]     tagfile = S_<j>_<h>_<w> lines (one GDN layer j per file)
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
ARM=A432; D=p69/$ARM; TF=$1; NM=$2; NW=${3:-64}; OUT=${4:-$D/cellsf$NW}; mkdir -p $OUT $D/done
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH P68_NOKV=1 E125_SYNC=1
[ -e $D/done/f${NW}_$NM ] && { echo already done; exit 0; }
U=$D/urunf_$NM; python3 code69/p69mk.py $TF $U || exit 1
CELLS=$(sed "s#.*#PLAN=$U=&:1000#" $TF | paste -sd,)
python -u code69/strided128_p69f.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file $D/teacher.pt --model $M --strides 128 --n $NW --noscore-whole --pfx --out $OUT --cells "$CELLS"; rc=$?
rm -rf $U; [ $rc = 0 ] && touch $D/done/f${NW}_$NM; exit $rc
