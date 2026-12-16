#!/bin/bash
# E-0128 p49 stride-1 unit-cost cells (gs15 aqrl_main). usage: p49u.sh <gpu> <listfile> [chunk=6]. Cells of listfile (p9/urun names) in chunks; each chunk x 4 quarters of 32 windows (stride 1 asserts > 32 requests),
# out p49/cells_q<q>. GPU must be < 100 MiB at each step. Resumable via p49/done.
G=$1; LF=$2; CH=${3:-6}; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; JL=$X/jobs_gs15.jsonl; mkdir -p p49/done logs
export TRITON_CACHE_DIR=/tmp/triton49_$G
source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
for q in 0 1 2 3; do [ -e p47/sub_q$q.json ] || exit 2; done
B=$(basename $LF .txt); split -l $CH -d -a 3 $LF p49/done/chunk_${B}_
for CF in $(ls p49/done/chunk_${B}_* | grep -v '\.'); do
  C=$(basename $CF); CELLS=$(sed s#.*#PLAN=p9/urun=\&:1000# $CF | paste -sd,)
  for q in 0 1 2 3; do N=${C}_q$q; [ -e p49/done/$N.ok ] && continue
    U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy before $N"; exit 3; }
    s=$(date +%s); echo "{\"run_id\": \"E-0128-p49-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
    python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2_s1.pt --model $W16 --strides 1 --sub p47/sub_q$q.json --keep --out p49/cells_q$q --cells "$CELLS" > logs/E-0128-p49-$N.log 2>&1; rc=$?
    echo "{\"run_id\": \"E-0128-p49-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
    [ $rc -eq 0 ] && touch p49/done/$N.ok || { echo "step $N failed rc $rc"; exit 1; }
  done
done
