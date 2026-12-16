#!/bin/bash
# E-0128 p48 (gs15 aqrl_main). usage: p48run.sh <gpu> <slot 0-3>. Whole-plan cells (8 plans of p48/addr, paired with the p47 U_base cells): slot 0 stride 128 (all 128 windows), every slot stride 1 on quarter q=slot (32 windows; >32 requests hit the fq125 index assert);
# then accuracy seeds 6-9 for the slot's tag (X72kv, X72st, A72f3, A93f3), one job per GPU. GPU must be < 100 MiB at each GPU step. Resumable via p48/done.
G=$1; SL=$2; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; JL=$X/jobs_gs15.jsonl; mkdir -p p48/done logs
export TRITON_CACHE_DIR=/tmp/triton48_$G
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
step() { N=$1; shift; [ -e p48/done/$N ] && return 0
  gpu_free || { echo "GPU $G busy before $N"; exit 3; }
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p48-$N\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  ( "$@" ) > logs/E-0128-p48-$N.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p48-$N\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  [ $rc -eq 0 ] && touch p48/done/$N || { echo "step $N failed rc $rc"; exit 1; }; }
CELLS=$(python3 -c "import json;print(','.join(f'PLAN=p48/addr={t}:1000' for t in json.load(open('p48/addr/runs.json'))))")
whole128() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
  python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2.pt --model $W16 --strides 128 --keep --out p48/cells_whole --cells "$CELLS"; }
whole1() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; rm -rf p48/cells_whole_s1_h$SL
  python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2_s1.pt --model $W16 --strides 1 --sub p47/sub_q$SL.json --keep --out p48/cells_whole_s1_h$SL --cells "$CELLS"; }
[ $SL = 0 ] && step whole128 whole128
step whole1_q$SL whole1
TAG=$(echo P48X72kv P48X72st P48A72f3 P48A93f3 | cut -d' ' -f$((SL + 1)))
echo "{\"run_id\": \"E-0128-$TAG\", \"exp\": \"E-0128\", \"event\": \"launch\", \"status\": \"running\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G (code/p39run.sh via p48run.sh)\", \"note\": \"$TAG seeds 6-9, 480 rows\"}" >> $JL
bash code/p39run.sh $G $TAG; true
echo "{\"run_id\": \"E-0128-$TAG\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G\"}" >> $JL
