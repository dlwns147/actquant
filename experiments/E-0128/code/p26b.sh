#!/bin/bash
# E-0128 p26 Part B worker (gs15 aqrl_main). usage: p26b.sh <gpu>. Steps: setup; (i) whole-plan JSD cells on the 120 cost traces (W4 and W16 student vs bf16 teacher) for J72, JW72, D82, DW82;
# (ii) 30 student-generated traces per plan (W4 deployment engine, seed 0), teacher dump (W16 A0) and W4 / W16 student cells per plan. Status in logs/p26b.status.
G=$1; X=/SSD/actquant_rloop/E-0128; E2=/SSD/actquant_rloop/E-0132; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
source $X/code/env128g.sh; cd $X || exit 1; export CUDA_VISIBLE_DEVICES=$G; mkdir -p logs p26
J(){ echo "{\"run_id\": \"E-0128-p26b-$1\", \"exp\": \"E-0128\", \"event\": \"$2\", \"t\": $(date +%s), \"gpu\": $G${3:+, $3}}" >> $X/jobs_gs15.jsonl; }
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy" > logs/p26b.status; exit 3; }
step(){ n=$1; shift; J $n started; "$@" > logs/E-0128-p26b-$n.log 2>&1; rc=$?; J $n end "\"rc\": $rc"; [ $rc -eq 0 ] || { echo "fail $n" > logs/p26b.status; exit 1; }; export TRITON_CACHE_DIR=/tmp/triton26b_$G; }
export TRITON_CACHE_DIR=/tmp/triton26b_$G
python3 code/mkb26.py setup > logs/p26b_setup.log 2>&1 || { echo "fail setup" > logs/p26b.status; exit 1; }
P=p26/addrB; C4="PLAN=$P=J72:1000,PLAN=$P=JW72:1000,PLAN=$P=D82:1000,PLAN=$P=DW82:1000"
step i_w4  python -u code/strided128_p8.py --traces p6/traces118p6.json --teacher-file p24/teacher_bf16_120.pt --strides 128 --keep --out p26/addrB_w4 --cells "$C4"
step i_w16 python -u code/strided128_p8.py --traces p6/traces118p6.json --teacher-file p24/teacher_bf16_120.pt --model $W16 --strides 128 --keep --out p26/addrB_w16 --cells "$C4"
# (ii) generation by each plan (deployment engine) on 30 items
for T in J72 JW72 D82 DW82; do
  case $T in J72) LN="BG_J72|M|$X/p26/addrB/kv_J72.json B26J72 $X/p26/addrB/plan_J72.pt 9161568|0";; JW72) LN="BG_JW72|M|$X/p26/addrB/kv_JW72.json B26JW72 $X/p26/addrB/plan_JW72.pt 9158752|0";;
    D82) LN="BG_D82|M|$X/p26/addrB/kv_D82.json B26D82 $X/p26/addrB/plan_D82.pt 9084000|0";; DW82) LN="BG_DW82|M|$X/p26/addrB/kv_DW82.json B26DW82 $X/p26/addrB/plan_DW82.pt 9078880|0";; esac
  grep -q "^BG_$T|" p26/accjobs.txt || echo "$LN" >> p26/accjobs.txt
done
for T in J72 JW72 D82 DW82; do
  step gen_$T env ITEMS=e137_math30.json bash code/p26acc.sh $G BG_$T
  python3 code/mkb26.py traces BG_$T >> logs/p26b_setup.log 2>&1
  step tea_$T python -u code/strided128_p8.py --traces p26/gen/traces_BG_$T.json --items $E2/items/e137_math30.json --cells A0:0 --model $W16 --dump-teacher p26/gen/teacher_$T.pt --strides 128 --out p26/gen/tmp_$T
  for M in w4 w16; do
    MA=""; [ $M = w16 ] && MA="--model $W16"
    step st_${T}_$M python -u code/strided128_p8.py --traces p26/gen/traces_BG_$T.json --items $E2/items/e137_math30.json --teacher-file p26/gen/teacher_$T.pt $MA --strides 128 --keep --out p26/gen_$M --cells "PLAN=$P=$T:1000"
  done
done
echo done > logs/p26b.status
