#!/bin/bash
# E-0128 p63 worker (gs15 aqrl_main). usage: p63w.sh <gpu> [Dlist="32 128"]. cwd /SSD/actquant_rloop/E-0128. Tasks (claim dir p63/claim/<n>, done marker p63/done/<n>), per D:
#  tD_b<h> teacher dumps (W4 model, A0 = unquantized, stride 1, 32 windows) -> mergeD -> cells stride D (128 windows, shards of 24) and stride 1 (4 batches of 32 windows x shards).
# Several workers (one per free GPU) may run at once. Stops (rc 1) on a failed step and releases its claim. A step starts only if the GPU has < 100 MiB used (checked twice 40 s apart before the first step).
G=$1; DL=${2:-"128"}; X=/SSD/actquant_rloop/E-0128; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; cd $X || exit 1; mkdir -p p63/done p63/claim logs; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton61_$G; source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
gpu_free || { echo "GPU $G busy"; exit 3; }; sleep 40; gpu_free || { echo "GPU $G busy (2nd)"; exit 3; }
run() { N=$1; shift; [ -e p63/done/$N ] && return 0; mkdir p63/claim/$N 2>/dev/null || return 0
  gpu_free || { echo "GPU $G busy before $N"; rmdir p63/claim/$N; exit 3; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p63-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p63-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p63-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  if [ $rc -eq 0 ]; then touch p63/done/$N; else echo "step $N failed rc $rc"; tail -n 40 logs/E-0128-p63-$N.log; rmdir p63/claim/$N; exit 1; fi; }
teach() { D=$1; h=$2; python -u code/strided128_p44.py --traces p63/traces_D$D.json --items p63/items_D$D.json --cells A0:0 --model $W4 --nwin $D --sub p63/sub_b$h.json --dump-teacher p63/teacher_D${D}_b$h.pt --strides 1 --out p63/tmp_teacher_D${D}_b$h; }
cells() { D=$1; ST=$2; B=$3; SH=$4; CELLS=$(sed 's#.*#PLAN=p63/urun=&:1000#' p63/shards/s$SH.txt | paste -sd,); SUB=""; OUT=p63/cells_D${D}_s${ST}
  [ "$B" != "all" ] && { SUB="--sub p63/sub_b$B.json"; OUT=${OUT}_b$B; }; [ "$ST" = "D" ] && ST=$D
  python -u code/strided128_p44.py --traces p63/traces_D$D.json --items p63/items_D$D.json --teacher-file p63/teacher_D$D.pt --model $W4 --nwin $D --strides $ST $SUB --out $OUT --cells "$CELLS"; }
NSH=$(ls p63/shards | wc -l)
smoke() { D=128; python3 -c "import json;json.dump(list(range(8)),open('p63/sub_smoke.json','w'))"
  python -u code/strided128_p44.py --traces p63/traces_D$D.json --items p63/items_D$D.json --cells A0:0 --model $W4 --nwin $D --sub p63/sub_smoke.json --dump-teacher p63/teacher_smoke.pt --strides 1 --out p63/tmp_smoke || return 1
  python -u code/strided128_p44.py --traces p63/traces_D$D.json --items p63/items_D$D.json --teacher-file p63/teacher_smoke.pt --model $W4 --nwin $D --strides 1 --sub p63/sub_smoke.json --out p63/cells_smoke \
    --cells PLAN=p63/urun=U_base:1000,PLAN=p63/urun=U_st_0_1_2:1000,PLAN=p63/urun=U_st_0_0_8:1000; }
run smoke smoke
for D in $DL; do
  for h in 0 1 2 3; do run tD${D}_b$h teach $D $h; done
  for h in 0 1 2 3; do while [ ! -e p63/done/tD${D}_b$h ]; do sleep 20; done; done
  run mergeD$D python code/p63merge.py $D
  while [ ! -e p63/done/mergeD$D ]; do sleep 20; done
  for h in 0 1 2 3; do for i in $(seq 0 $((NSH - 1))); do run c${D}_s1_b${h}_s$i cells $D 1 $h $i; done; done
done
echo "worker $G finished"
