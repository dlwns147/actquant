#!/bin/bash
# E-0128 p68 Slurm worker (container, cwd /SSD/actquant_rloop/E-0128). usage: p68w.sh teach <S> | cells <S> <tagfile> <name>   (S = stride)
# Reference = same W4 model, KV bf16 (P68_NOKV=1), state fp32 (A0). Cell = ONLY head's state quantized (others fp32). cost = JSD(ref, cell).
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; export PYTHONPATH=/SSD/actquant_rloop/E-0128/code52:$PYTHONPATH; export P68_NOKV=1; export E125_SYNC=${E125_SYNC:-1}; mkdir -p p68/cells
if [ "$1" = teach ]; then S=$2; [ -e p68/teacher_s$S.pt ] && exit 0
  python -u code52/strided128_p68.py --traces p47/traces_wt2.json --items p47/items_wt2.json --cells A0:0 --model $M --dump-teacher p68/teacher_s$S.pt --strides $S --out p68/tmp_teacher_s$S && rm -rf p68/tmp_teacher_s$S; exit $?; fi
S=$2; TF=$3; N=$4; [ -e p68/done/$N ] && { echo already done; exit 0; }
U=p68/urun_$N; python3 code52/p68mk.py $TF $U || exit 1
CELLS=$(sed "s#.*#PLAN=$U=&:1000#" $TF | paste -sd,)
python -u code52/strided128_p68.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p68/teacher_s$S.pt --model $M --strides $S --keep --out p68/cells_s$S --cells "$CELLS"; rc=$?
rm -rf $U; [ $rc = 0 ] && touch p68/done/$N; exit $rc
