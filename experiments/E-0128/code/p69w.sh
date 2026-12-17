#!/bin/bash
# E-0128 p69 gs15 worker (container aqrl_main, cwd /SSD/actquant_rloop/E-0128, env128g.sh sourced by job128.sh). CUDA_VISIBLE_DEVICES set by the caller.
# usage: p69w.sh <ARM> teach | <ARM> cells <tagfile> <name>     ARM = A16 (orig W16 weights, bf16) | A32 (orig weights, fp32 compute) | A432 (W4 weights, fp32 compute)
# Reference = same arm, KV bf16 (P68_NOKV=1), state fp32. Cell = ONLY the head's state quantized. cost = JSD(ref, cell).
ARM=$1; MODE=$2; D=p69/$ARM; mkdir -p $D/cells $D/done
case $ARM in A16) M=/SSD/huggingface/Qwen/Qwen3.5-4B; export P69_DTYPE=bfloat16;; A32) M=/SSD/huggingface/Qwen/Qwen3.5-4B; export P69_DTYPE=float32;;
  A432) M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; export P69_DTYPE=float32;; *) echo bad arm; exit 2;; esac
export PYTHONPATH=/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH P68_NOKV=1 E125_SYNC=1; [ "$P69_DTYPE" = float32 ] && export TRITON_F32_DEFAULT=ieee
if [ "$MODE" = teach ]; then [ -e $D/teacher.pt ] && exit 0
  python -u code69/strided128_p69.py --traces p47/traces_wt2.json --items p47/items_wt2.json --cells A0:0 --model $M --dump-teacher $D/teacher.pt --strides 128 --out $D/tmp_teacher && rm -rf $D/tmp_teacher; exit $?; fi
TF=$3; N=$4; [ -e $D/done/$N ] && { echo already done; exit 0; }
U=$D/urun_$N; python3 code69/p69mk.py $TF $U || exit 1
CELLS=$(sed "s#.*#PLAN=$U=&:1000#" $TF | paste -sd,)
python -u code69/strided128_p69.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file $D/teacher.pt --model $M --strides 128 --keep --out $D/cells --cells "$CELLS"; rc=$?
rm -rf $U; [ $rc = 0 ] && touch $D/done/$N; exit $rc
