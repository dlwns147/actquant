#!/bin/bash
# E-0168 p3 B1 replay worker v2 (CUDA_VISIBLE_DEVICES set by caller). Lives in /SSD/actquant_rloop/E-0168/p3/code.
# modes: teach_bf16 <name> | self_bf16 <name> | teach_matched (old diagnostic) | cells <outname> TAG=planfile=bytes...   env TEACHER=bf16 (default) | matched
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
R=/SSD/actquant_rloop/E-0168/p3/b1; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; ORIG=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
PP=/SSD/actquant_rloop/E-0155/code:/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69
A="--traces $R/data/wt_traces.json --items $R/data/wt_items.json --strides 16 --util 0.92 --kvtok 500000 --sub $R/data/sub8.json"
MODE=$1; shift; TEACHER=${TEACHER:-bf16}
if [ "$MODE" = teach_bf16 ] || [ "$MODE" = self_bf16 ]; then   # original bf16 weights, bf16 compute, KV never quantized, no state quantization (F32 plan = fp32 state, no rounding)
  export P69_DTYPE=bfloat16 PYTHONPATH=$PP:$PYTHONPATH E125_SYNC=1 P68_NOKV=1; NM=$1; U=$R/urun/teach_bf16; python3 /SSD/actquant_rloop/E-0128/code76/p76mk.py $U - || exit 1
  if [ "$MODE" = teach_bf16 ]; then python -u /SSD/actquant_rloop/E-0155/code/strided128_p155.py $A --model $ORIG --cells PLAN=$U=F32:1000 --dump-teacher $R/data/teacher_wt8_bf16_$NM.pt --out $R/out/tmp_$NM
  else python -u /SSD/actquant_rloop/E-0155/code/strided128_p155.py $A --model $ORIG --teacher-file $R/data/teacher_wt8_bf16_$2.pt --keep --cells PLAN=$U=F32:1000 --out $R/out/self_$NM; fi; exit $?; fi
# plan cells: W4 weights, fp32 state codec path, K3 KV (the deployed arm)
export P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=$PP:$PYTHONPATH E125_SYNC=1; unset P68_NOKV
if [ "$TEACHER" = bf16 ]; then TF=$R/data/teacher_wt8_bf16_a.pt; else TF=$R/data/teacher_wt8_k3on.pt; fi
NM=$1; shift; U=$R/urun/$NM; python3 /SSD/actquant_rloop/E-0128/code76/p76mk.py $U - "$@" || exit 1
CELLS=$(for a in "$@"; do echo -n "PLAN=$U=${a%%=*}:1000,"; done); CELLS=${CELLS%,}
python -u /SSD/actquant_rloop/E-0155/code/strided128_p155.py $A --model $W4 --teacher-file $TF --keep --out $R/out/$NM --cells "$CELLS"; exit $?
