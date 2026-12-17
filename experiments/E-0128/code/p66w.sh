#!/bin/bash
# E-0128 p66 worker (gs15 aqrl_main). usage: p66w.sh <gpu> [smoke]. Reuses p64/teacher_s128.pt and p64 B2 cell (p64/cells128/PLAN_B2_m1000_s128.json). Stride 128 only (G-51).
# Steps: smoke (1 cell R3_0) then shards p66/shards/s<kk>_w<w>.txt in file-name order (kk-major, widths interleaved), claim dir p66/claim/<n>, done marker p66/done/<n>, cells -> p66/cells.
# Starts a step only if GPU has < 100 MiB used (checked twice 40 s apart). Several workers may run. Stops (rc 1) on a failed step and releases its claim.
G=$1; X=/SSD/actquant_rloop/E-0128; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; cd $X || exit 1; mkdir -p p66/done p66/claim p66/cells logs; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton66_$G; source code/env128g.sh; export PYTHONPATH=$X/code52:$PYTHONPATH; export CUDA_VISIBLE_DEVICES=$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
gpu_free || { echo "GPU $G busy"; exit 3; }; sleep 40; gpu_free || { echo "GPU $G busy (2nd)"; exit 3; }
run() { N=$1; shift; [ -e p66/done/$N ] && return 0; mkdir p66/claim/$N 2>/dev/null || return 0
  gpu_free || { echo "GPU $G busy before $N"; rmdir p66/claim/$N; exit 3; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p66-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p66-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p66-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  if [ $rc -eq 0 ]; then touch p66/done/$N; else echo "step $N failed rc $rc"; tail -n 40 logs/E-0128-p66-$N.log; rmdir p66/claim/$N; exit 1; fi; }
cells() { LF=$1; OD=$2; CELLS=$(sed 's#.*#PLAN=p66/urun=&:1000#' $LF | paste -sd,)
  python -u code52/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p64/teacher_s128.pt --model $W4 --strides 128 --keep --out $OD --cells "$CELLS"; }
smoke() { echo R3_0 > p66/smoke.txt; cells p66/smoke.txt p66/cells_smoke; }
run smoke smoke
while [ ! -e p66/done/smoke ]; do sleep 20; done
[ "$2" = smoke ] && { echo "smoke done"; exit 0; }
for f in p66/shards/s*.txt; do b=$(basename $f .txt); run c_$b cells $f p66/cells; done
echo "worker $G finished"
