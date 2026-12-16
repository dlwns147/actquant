#!/bin/bash
# E-0128 p47 stage A (gs15 aqrl_main). usage: p47run.sh <gpu> <slot 0-3>. Slot 0 dumps the teacher (128 windows); every slot then runs state shards (s$i, i%4==slot) + 12 KV cells (p47/kvs/k$slot.txt) on p47/ traces+items (128 x 2048 wt2 train).
# Each GPU step starts only if the GPU has < 100 MiB used. Resumable via p47/done.
G=$1; SL=$2; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; mkdir -p p47/done p47/cells p47/kvs logs; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton47_$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
step() { N=$1; NG=$2; shift 2; [ -e p47/done/$N ] && return 0
  [ "$NG" = 1 ] && { gpu_free || { echo "GPU $G busy before $N"; exit 3; }; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p47-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p47-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p47-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  [ $rc -eq 0 ] && touch p47/done/$N || { echo "step $N failed rc $rc"; exit 1; }; }
teacher() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --cells A0:0 --model $W16 --dump-teacher p47/teacher_wt2.pt --strides 128 --out p47/tmp_teacher; }
cells() { N=$1; shift; source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; CELLS=$(sed s#.*#PLAN=p9/urun=\&:1000# "$@" | paste -sd,)
  python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2.pt --model $W16 --strides 128 --keep --out p47/cells --cells "$CELLS"; }
python3 - <<P
U=[l.strip() for l in open('p46/kvcells.txt') if l.strip()]; SL=$SL
open(f'p47/kvs/k{SL}.txt','w').write('\n'.join(U[SL::4])+'\n')
P
[ $SL = 0 ] && step teacher 1 teacher
while [ ! -e p47/done/teacher ]; do sleep 20; done
for S in $(ls p34/shards | sed s/.txt//); do i=$((10#${S#s})); [ $((i % 4)) = $SL ] && step u_$S 1 cells $S p34/shards/$S.txt; done
step kv$SL 1 cells kv$SL p47/kvs/k$SL.txt
