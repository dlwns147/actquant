#!/bin/bash
# p74 worker (container aqrl_main, cwd E-0128). usage: p74f.sh <tagfile> <name> <NW> <stride> <outdir> <kv:0|1> [A0] ; env E74_REPLAY (1 = deployment-exact carried state, 0 = old prefill GGA), P74_DUMP/P74_DJ (state dump)
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1
TF=$1; NM=$2; NW=$3; S=$4; OUT=$5; KV=$6; EXTRA=$7; mkdir -p $OUT p74/done
if [ "$KV" = 1 ]; then unset P68_NOKV; else export P68_NOKV=1; fi
[ -e p74/done/${NM}_s$S ] && { echo already done; exit 0; }
TS=$S; [ $S = 1 ] && TS=16
U=p74/urun_${NM}_s$S; rm -rf $U; python3 code71/p71mk.py $TF $U || exit 1
CELLS=$(sed "s#.*#PLAN=$U=&:1000#" $TF | paste -sd,)
RUN="python3 -u code74/strided128_p74.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p71/teacher_s$TS.pt --model $M --strides $S --n $NW --noscore-whole --pfx"
# p74: A0 in its own process (mixing A0 with PLAN cells tripped an assertion)
if [ -n "$EXTRA" ]; then ${RUN% --pfx} --out $OUT/a0 --cells "A0:0"; rc=$?; [ $rc = 0 ] || { rm -rf $U; exit $rc; }; fi
$RUN --out $OUT --cells "$CELLS"; rc=$?
rm -rf $U; [ $rc = 0 ] && touch p74/done/${NM}_s$S; exit $rc
