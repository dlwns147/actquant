#!/bin/bash
# E-0128 p34 worker (gs15 aqrl_main). usage: p34run.sh <gpu>. Claim-based job list; any number of workers (one per free GPU) may run it. Needs GPU < 100 MiB at every job start.
G=$1; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; T0=$(date +%s)
source $X/code/env128g.sh; cd $X || exit 1; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton34_$G
mkdir -p p34/claims p34/done p34/cells p34/jsd logs
JL=$X/jobs_gs15.jsonl
SH=$(ls p9/shards | sed s/.txt//)
JOBS="prep teacher jsd128 $(for s in $SH; do echo u_$s; done | paste -sd' ') post accDW16 accDW16r jsd1_D82 jsd1_DG82 jsd1_DW82 jsd1_JG72 jsd1_JW72"
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
dep_ok() {  # $1 job
  case $1 in
    prep|teacher) return 0;;
    jsd128|jsd1_*|u_*) [ -e p34/done/prep ] && [ -e p34/done/teacher ];;
    post) for s in $SH; do [ -e p34/done/u_$s ] || return 1; done;;
    acc*) [ -e p34/done/post ];;
  esac
}
needs_gpu() { case $1 in prep|post) return 1;; *) return 0;; esac; }
run_job() {
  J=$1; RID=E-0128-p34-$J; s=$(date +%s); echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  case $J in
    prep) python3 code/p34_prep.py > logs/$RID.log 2>&1;;
    teacher) python -u code/strided128_p8.py --traces p34/traces_w16.json --cells A0:0 --model $W16 --dump-teacher p34/teacher_w16.pt --strides 128 --out p34/tmp_teacher > logs/$RID.log 2>&1;;
    jsd128) python -u code/strided128_p8.py --traces p34/traces_w16.json --teacher-file p34/teacher_w16.pt --model $W16 --sub p34/sub_w16.json --strides 128 --keep --out p34/jsd --cells "PLAN=p29/addr=D82:1000,PLAN=p29/addr=DG82:1000,PLAN=p29/addr=DW82:1000,PLAN=p29/addr=JG72:1000,PLAN=p29/addr=JW72:1000" > logs/$RID.log 2>&1;;
    jsd1_*) T=${J#jsd1_}; python -u code/strided128_p8.py --traces p34/traces_w16.json --teacher-file p34/teacher_w16.pt --model $W16 --sub p34/sub_w16.json --strides 1 --keep --out p34/jsd --cells "PLAN=p29/addr=$T:1000" > logs/$RID.log 2>&1;;
    u_*) S=${J#u_}; CELLS=$(sed s#.*#PLAN=p9/urun=\&:1000# p34/shards/$S.txt | paste -sd,)
         python -u code/strided128_p8.py --traces p34/traces_w16.json --teacher-file p34/teacher_w16.pt --model $W16 --strides 128 --keep --out p34/cells --cells "$CELLS" > logs/$RID.log 2>&1;;
    post) bash code/p34post.sh > logs/$RID.log 2>&1;;
    accDW16) bash p12/p12acc.sh $G DW16 > logs/$RID.log 2>&1;;
    accDW16r) bash p12/p12acc.sh $G DW16r > logs/$RID.log 2>&1;;
  esac
  rc=$?; echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  return $rc
}
while true; do
  [ $(( $(date +%s) - T0 )) -gt 50400 ] && { echo "time limit"; exit 2; }
  alld=1; prog=0
  for J in $JOBS; do
    [ -e p34/done/$J ] && continue; alld=0
    dep_ok $J || continue
    if needs_gpu $J; then gpu_free || continue; fi
    mkdir p34/claims/$J 2>/dev/null || continue
    if run_job $J; then touch p34/done/$J; else rmdir p34/claims/$J; echo "job $J failed"; exit 1; fi
    prog=1; break
  done
  [ $alld = 1 ] && break
  [ $prog = 0 ] && sleep 30
done
echo "worker $G done"
