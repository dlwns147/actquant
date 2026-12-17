#!/bin/bash
# E-0128 p70 worker (container aqrl_main, cwd /SSD/actquant_rloop/E-0128): KV unit cells, A432 reference (teacher p69/A432/teacher.pt), fp32 compute, state fp32, prefix reuse.
# usage: p70f.sh <tagfile> <name> <N windows> [outdir]   (one attention layer's tags per file keeps prefix reuse effective)
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
D=p69/A432; TF=$1; NM=$2; NW=${3:-64}; OUT=${4:-p70/cells$NW}; mkdir -p $OUT p70/done
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code70:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1
unset P68_NOKV
[ -e p70/done/f${NW}_$NM ] && { echo already done; exit 0; }
U=p70/urun_$NM; rm -rf $U; python3 code70/p70mk.py $TF $U || exit 1
CELLS=$(sed "s#.*#PLAN=$U=&:1000#" $TF | paste -sd,)
python -u code70/strided128_p70.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file $D/teacher.pt --model $M --strides 128 --n $NW --noscore-whole --pfx --out $OUT --cells "$CELLS"; rc=$?
rm -rf $U; [ $rc = 0 ] && touch p70/done/f${NW}_$NM; exit $rc
