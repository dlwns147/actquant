#!/bin/bash
# E-0128 p61 worker (gs15 aqrl_main). usage: p61w.sh <gpu> [Dlist="32 128"]. cwd /SSD/actquant_rloop/E-0128. Tasks (claim dir p61/claim/<n>, done marker p61/done/<n>), per D:
#  tD_b<h> teacher dumps (W4 model, A0 = unquantized, stride 1, 32 windows) -> mergeD -> cells stride D (128 windows, shards of 24) and stride 1 (4 batches of 32 windows x shards).
# Several workers (one per free GPU) may run at once. Stops (rc 1) on a failed step and releases its claim. A step starts only if the GPU has < 100 MiB used (checked twice 40 s apart before the first step).
G=$1; DL=${2:-"32 128"}; X=/SSD/actquant_rloop/E-0128; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; cd $X || exit 1; mkdir -p p61/done p61/claim logs; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton61_$G; source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
gpu_free || { echo "GPU $G busy"; exit 3; }; sleep 40; gpu_free || { echo "GPU $G busy (2nd)"; exit 3; }
run() { N=$1; shift; [ -e p61/done/$N ] && return 0; mkdir p61/claim/$N 2>/dev/null || return 0
  gpu_free || { echo "GPU $G busy before $N"; rmdir p61/claim/$N; exit 3; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p61-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p61-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p61-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  if [ $rc -eq 0 ]; then touch p61/done/$N; else echo "step $N failed rc $rc"; tail -n 40 logs/E-0128-p61-$N.log; rmdir p61/claim/$N; exit 1; fi; }
teach() { D=$1; h=$2; python -u code/strided128_p44.py --traces p61/traces_D$D.json --items p61/items_D$D.json --cells A0:0 --model $W4 --nwin $D --sub p61/sub_b$h.json --dump-teacher p61/teacher_D${D}_b$h.pt --strides 1 --out p61/tmp_teacher_D${D}_b$h; }
cells() { D=$1; ST=$2; B=$3; SH=$4; CELLS=$(sed 's#.*#PLAN=p61/urun=&:1000#' p61/shards/s$SH.txt | paste -sd,); SUB=""; OUT=p61/cells_D${D}_s${ST}
  [ "$B" != "all" ] && { SUB="--sub p61/sub_b$B.json"; OUT=${OUT}_b$B; }; [ "$ST" = "D" ] && ST=$D
  python -u code/strided128_p44.py --traces p61/traces_D$D.json --items p61/items_D$D.json --teacher-file p61/teacher_D$D.pt --model $W4 --nwin $D --strides $ST $SUB --out $OUT --cells "$CELLS"; }
NSH=$(ls p61/shards | wc -l)
smoke() { D=32; python3 -c "import json;json.dump(list(range(8)),open('p61/sub_smoke.json','w'))"
  python -u code/strided128_p44.py --traces p61/traces_D$D.json --items p61/items_D$D.json --cells A0:0 --model $W4 --nwin $D --sub p61/sub_smoke.json --dump-teacher p61/teacher_smoke.pt --strides 1 --out p61/tmp_smoke || return 1
  python -u code/strided128_p44.py --traces p61/traces_D$D.json --items p61/items_D$D.json --teacher-file p61/teacher_smoke.pt --model $W4 --nwin $D --strides 1,32 --sub p61/sub_smoke.json --out p61/cells_smoke \
    --cells PLAN=p61/urun=U_base:1000,PLAN=p61/urun=U_st_0_0_2:1000,PLAN=p61/urun=U_st_0_0_4:1000,PLAN=p61/urun=U_st_0_0_3:1000; }
run smoke smoke
for D in $DL; do
  for h in 0 1 2 3; do run tD${D}_b$h teach $D $h; done
  for h in 0 1 2 3; do while [ ! -e p61/done/tD${D}_b$h ]; do sleep 20; done; done
  run mergeD$D python code/p61merge.py $D
  while [ ! -e p61/done/mergeD$D ]; do sleep 20; done
  for i in $(seq 0 $((NSH - 1))); do run c${D}_sD_s$i cells $D D all $i; done
  for h in 0 1 2 3; do for i in $(seq 0 $((NSH - 1))); do run c${D}_s1_b${h}_s$i cells $D 1 $h $i; done; done
done
echo "worker $G finished"
