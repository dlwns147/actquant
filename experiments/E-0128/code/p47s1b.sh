#!/bin/bash
# E-0128 p47 stride-1 whole-plan cells in 4 quarters of 32 windows (64/128 requests at stride 1 hit a device-side index assert in the fq125 decode path; 32 works). usage: p47s1b.sh <gpu> <q> [<q>...]
G=$1; shift; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; export TRITON_CACHE_DIR=/tmp/triton47s_$G; JL=$X/jobs_gs15.jsonl
source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
CELLS=$(python3 -c "import json;print('PLAN=p9/urun=U_base:1000,'+','.join(f'PLAN=p47/addr={t}:1000' for t in json.load(open('p47/addr/runs.json'))))")
for h in "$@"; do
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p47-s1q$h\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  python3 -c "import json;json.dump(list(range($h,128,4)), open('p47/sub_q$h.json','w'))"
  rm -rf p47/cells_whole_s1_h$h
  python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2_s1.pt --model $W16 --strides 1 --sub p47/sub_q$h.json --keep --out p47/cells_whole_s1_h$h --cells "$CELLS" > logs/E-0128-p47-whole1_q$h.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0128-p47-s1q$h\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
done
