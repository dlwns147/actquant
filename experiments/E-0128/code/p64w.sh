#!/bin/bash
# E-0128 p64 worker (gs15 aqrl_main, cwd-independent). usage: p64w.sh <gpu> [nostart]. W4 model, p47 traces/items (128 x 2048 wt2), K3 KV, base B2 (all state heads 2 bit).
# Steps (claim dir p64/claim/<n>, done marker p64/done/<n>): teach128, teach16 (A0 teacher dumps), smoke (B2 + 2 cells, both strides), then shards128/s<i> and shards16/s<i> (48 tags each).
# A step starts only if the GPU has < 100 MiB used (checked twice 40 s apart before the first step). Several workers (one per free GPU) may run at once. Stops (rc 1) on a failed step and releases its claim.
G=$1; X=/SSD/actquant_rloop/E-0128; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; cd $X || exit 1; mkdir -p p64/done p64/claim p64/cells128 p64/cells16 logs; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton64_$G; source code/env128g.sh; export PYTHONPATH=$X/code52:$PYTHONPATH; export CUDA_VISIBLE_DEVICES=$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
gpu_free || { echo "GPU $G busy"; exit 3; }; sleep 40; gpu_free || { echo "GPU $G busy (2nd)"; exit 3; }
run() { N=$1; shift; [ -e p64/done/$N ] && return 0; mkdir p64/claim/$N 2>/dev/null || return 0
  gpu_free || { echo "GPU $G busy before $N"; rmdir p64/claim/$N; exit 3; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p64-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p64-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p64-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  if [ $rc -eq 0 ]; then touch p64/done/$N; else echo "step $N failed rc $rc"; tail -n 40 logs/E-0128-p64-$N.log; rmdir p64/claim/$N; exit 1; fi; }
teach() { S=$1; python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --cells A0:0 --model $W4 --dump-teacher p64/teacher_s$S.pt --strides $S --out p64/tmp_teacher_s$S; }
cells() { S=$1; LF=$2; OD=$3; CELLS=$(sed 's#.*#PLAN=p64/urun=&:1000#' $LF | paste -sd,)
  python -u code52/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p64/teacher_s$S.pt --model $W4 --strides $S --keep --out $OD --cells "$CELLS"; }
smoke() { printf 'B2\nH_0_0_3\nH_0_0_8\n' > p64/smoke.txt; cells 128 p64/smoke.txt p64/cells_smoke128 && cells 16 p64/smoke.txt p64/cells_smoke16; }
run teach128 teach 128; run teach16 teach 16
while [ ! -e p64/done/teach128 ] || [ ! -e p64/done/teach16 ]; do sleep 20; done
run smoke smoke
while [ ! -e p64/done/smoke ]; do sleep 20; done
[ "$2" = nostart ] && { echo "smoke done, nostart"; exit 0; }
for S in 128 16; do for f in p64/shards$S/s*.txt; do b=$(basename $f .txt); run c${S}_$b cells $S $f p64/cells$S; done; done
echo "worker $G finished"
