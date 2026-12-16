#!/bin/bash
# E-0128 p46 stage A (gs15 aqrl_main). usage: p46run.sh <gpu>. Step 1: 48 KV unit cells (KIVI g128 width alone, state fp32) under the p44 protocol (same items/traces/teacher); step 2a: 6 whole-plan cells; post -> p46/costs_kv.npz.
G=$1; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; mkdir -p p46/done logs p46/cells p46/cells_whole; JL=$X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton46_$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
step() { N=$1; NG=$2; shift 2; [ -e p46/done/$N ] && return 0
  [ "$NG" = 1 ] && { gpu_free || { echo "GPU $G busy before $N"; exit 3; }; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p46-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p46-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p46-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  [ $rc -eq 0 ] && touch p46/done/$N || { echo "step $N failed rc $rc"; exit 1; }; }
setup() { source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; python3 code/p46setup.py; }
kvu() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; CELLS=$(sed s#.*#PLAN=p9/urun=\&:1000# p46/kvcells.txt | paste -sd,)
  python -u code/strided128_p44.py --traces p44/traces_wt2.json --items p44/items_wt2.json --teacher-file p44/teacher_wt2.pt --model $W16 --strides 128 --keep --out p46/cells --cells "$CELLS"; }
whole() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; CELLS=$(python3 -c "import json;print(','.join(f'PLAN=p46/addr={t}:1000' for t in json.load(open('p46/addr/runs.json'))))")
  python -u code/strided128_p44.py --traces p44/traces_wt2.json --items p44/items_wt2.json --teacher-file p44/teacher_wt2.pt --model $W16 --strides 128 --keep --out p46/cells_whole --cells "$CELLS"; }
post() { source code/env128g.sh; cp p44/cells/PLAN_U_base_m1000_s128.* p46/cells/
  python3 code/mkwin24.py p46/cells p44/traces_wt2.json p9/uplans/units.json p46/units_kv && python3 code/mkcosts9.py p46/units_kv_win.npz p9/uplans/units.json p46/costs9_kv.npz; }
step setup 0 setup; step kvu 1 kvu; step whole 1 whole; step post 0 post
